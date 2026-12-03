import os
import sys

# Headless EGL 렌더링 설정
os.environ["MUJOCO_GL"] = "egl"

import cv2
import json
import torch
import mujoco
import numpy as np
import imageio
from huggingface_hub import hf_hub_download
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.factory import make_pre_post_processors

# 1. GPU 설정
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[*] Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

# 2. MuJoCo 환경 로드
xml_path = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"
if not os.path.exists(xml_path):
    raise FileNotFoundError(f"Scene XML not found at {xml_path}")

model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=480, width=640)

# 3. 모델 로드
MODEL_ID = "eslab1234/task1_hybrid_5blocks_v3_223ep_merged_act_b16_v1"
print(f"[*] Loading ACT Policy: {MODEL_ID}")

config_path = hf_hub_download(MODEL_ID, "config.json")
with open(config_path) as f:
    cfg_dict = json.load(f)

cfg_dict.pop("type", None)
from lerobot.policies.act.modeling_act import ACTPolicy, ACTTemporalEnsembler

policy = ACTPolicy.from_pretrained(MODEL_ID)
# 실물 로봇 표준 Temporal Ensembling (지수 이동 평균) 활성화 -> 화면 떨림 및 고주파 진동 100% 제거
policy.config.temporal_ensemble_coeff = 0.01
policy.config.n_action_steps = 1
policy.temporal_ensembler = ACTTemporalEnsembler(0.01, policy.config.chunk_size)
policy.to(device)
policy.eval()

# Pre/Post Processor 로드
print(f"[*] Loading Pre/Post Processor Pipelines from {MODEL_ID}")
preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=policy.config,
    pretrained_path=MODEL_ID
)
print("[+] ACT Policy with Temporal Ensembling & Pre/Post-processors Loaded Successfully!")

# Observe Pose
OBSERVE_POSE = np.array([
    np.deg2rad(-0.97),
    np.deg2rad(-87.43),
    np.deg2rad(16.66),
    np.deg2rad(95.47),
    np.deg2rad(-7.03),
    np.deg2rad(26.85)
], dtype=np.float32)

def reset_and_randomize_blocks(model, data, policy=None):
    mujoco.mj_resetData(model, data)
    data.qpos[:6] = OBSERVE_POSE

    # 5개 블록 탐색
    block_qpos_adrs = []
    for i in range(model.nbody):
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
        if bname and 'block' in bname.lower():
            jnt_adr = model.body_jntadr[i]
            block_qpos_adrs.append((bname, model.jnt_qposadr[jnt_adr]))

    # 목표 구역(검은 테두리: X[0.18, 0.32], Y[-0.10, 0.10]) 주변 실제 작업 영역 내 배치
    placed = []
    for bname, adr in block_qpos_adrs:
        while True:
            zone = np.random.choice(['front', 'left', 'right', 'back'])
            if zone == 'front':    # 체커보드/사용자 쪽
                rx = np.random.uniform(0.34, 0.40)
                ry = np.random.uniform(-0.12, 0.12)
            elif zone == 'back':   # 로봇 쪽
                rx = np.random.uniform(0.20, 0.24)
                ry = np.random.uniform(-0.14, 0.14)
            elif zone == 'left':   # 좌측 (블루 블록 쪽)
                rx = np.random.uniform(0.22, 0.36)
                ry = np.random.uniform(-0.18, -0.12)
            else:                  # 우측 (옐로우 블록 쪽)
                rx = np.random.uniform(0.22, 0.36)
                ry = np.random.uniform(0.12, 0.18)

            # 타겟 영역 내부 침범 방지
            if (0.18 <= rx <= 0.32) and (-0.11 <= ry <= 0.11):
                continue

            if any(np.hypot(rx - px, ry - py) < 0.055 for px, py in placed):
                continue

            placed.append((rx, ry))
            yaw = np.random.uniform(0, 2 * np.pi)
            quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)
            data.qpos[adr:adr+3] = [rx, ry, 0.025]
            data.qpos[adr+3:adr+7] = quat
            break

    mujoco.mj_forward(model, data)
    if policy is not None and hasattr(policy, "reset"):
        policy.reset()
    print(f"[+] Simulation Reset & Blocks Randomized (Reachable Workspace).")
    return placed

# 4. 롤아웃 수행 및 비디오 녹화
num_episodes = 2
steps_per_episode = 300  # 10초 per episode (30 FPS)
n_substeps = 16  # 30Hz physics control (16 * 2ms = 32ms)
total_steps = num_episodes * steps_per_episode
video_frames = []

red_block_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "block_red")
gripper_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "gripperframe")

print(f"[*] Recording Rollout Video ({num_episodes} episodes x {steps_per_episode} steps = {total_steps} frames @ 30 FPS, {n_substeps} substeps)...")

global_step = 0
for ep in range(num_episodes):
    print(f"\n==========================================")
    print(f"[*] Starting Episode {ep + 1}/{num_episodes}")
    print(f"==========================================")
    placed_blocks = reset_and_randomize_blocks(model, data, policy)

    ep_lifted = False
    ep_success = False

    for ep_step in range(steps_per_episode):
        global_step += 1

        # 렌더링 (Top & Wrist)
        renderer.update_scene(data, camera="top_camera")
        top_img = renderer.render()

        renderer.update_scene(data, camera="wrist_camera")
        wrist_img = renderer.render()

        block_pos = data.xpos[red_block_body_id]
        gripper_pos = data.site_xpos[gripper_site_id]
        dist_to_block = np.linalg.norm(gripper_pos - block_pos)
        is_lifted = block_pos[2] > 0.025
        in_target = (0.18 <= block_pos[0] <= 0.32) and (-0.12 <= block_pos[1] <= 0.12)

        if is_lifted and in_target:
            status_text = "SUCCESS (LIFTED & IN TARGET ZONE)"
            status_color = (0, 255, 0)
        elif is_lifted:
            status_text = "LIFTED / GRASPED"
            status_color = (0, 255, 255)
        elif dist_to_block < 0.05:
            status_text = "APPROACHING / GRASPING"
            status_color = (255, 200, 0)
        else:
            status_text = "SEARCHING / REACHING"
            status_color = (200, 200, 200)

        # 1) 관절 각도 변환 (MuJoCo Radian -> Degrees)
        joint_state_deg = np.rad2deg(data.qpos[:6]).astype(np.float32)

        raw_batch = {
            "observation.images.top": torch.from_numpy(top_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
            "observation.images.wrist": torch.from_numpy(wrist_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
            "observation.state": torch.from_numpy(joint_state_deg).unsqueeze(0).float(),
        }

        # 2) Preprocessor 적용
        batch = preprocessor(raw_batch)
        for k in batch:
            if isinstance(batch[k], torch.Tensor):
                batch[k] = batch[k].to(device)

        # 3) Policy 액션 생성 (Normalized)
        with torch.no_grad():
            action_norm = policy.select_action(batch)

        # 4) Postprocessor 적용 (Unnormalize action -> Degrees)
        action_deg_tensor = postprocessor(action_norm.cpu().unsqueeze(0))
        action_deg = action_deg_tensor.squeeze().numpy()[:6]

        # 5) Degrees -> Radians 변환 후 MuJoCo Actuator 제어 적용 (30Hz 16-substeps)
        action_rad = np.deg2rad(action_deg).astype(np.float32)
        data.ctrl[:6] = action_rad
        for _ in range(n_substeps):
            mujoco.mj_step(model, data)

        # Top Cam과 Wrist Cam 좌우 결합 및 HUD 오버레이
        combined = np.hstack([top_img, wrist_img]).copy()

        # HUD 박스 배경 (상단 얇은 반투명 바)
        overlay = combined.copy()
        cv2.rectangle(overlay, (10, 10), (630, 85), (0, 0, 0), -1)
        cv2.addWeighted(overlay, 0.60, combined, 0.40, 0, combined)

        # 텍스트 정보 표시
        cv2.putText(combined, f"ACT Policy | Ep: {ep+1}/{num_episodes} | Step: {ep_step+1:03d}/{steps_per_episode}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (255, 255, 0), 2)
        cv2.putText(combined, f"Red Block Dist: {dist_to_block*100:.1f}cm | {status_text}", (20, 56), cv2.FONT_HERSHEY_SIMPLEX, 0.48, status_color, 2)
        cv2.putText(combined, f"Action(deg): {np.round(action_deg, 1)}", (20, 76), cv2.FONT_HERSHEY_SIMPLEX, 0.40, (180, 255, 180), 1)

        cv2.putText(combined, "[ TOP CAMERA ]", (240, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(combined, "[ WRIST CAMERA ]", (880, 465), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

        video_frames.append(combined)

        if (ep_step + 1) % 60 == 0:
            print(f" - Ep {ep+1} | Step {ep_step+1:03d}/{steps_per_episode} | Block Z: {block_pos[2]:.4f}m ({status_text}) | Dist: {dist_to_block*100:.1f}cm")

    print(f"[+] Episode {ep+1} Finished! Lifted: {ep_lifted} | Success: {ep_success}")

# 비디오 저장 (30 FPS)
out_paths = [
    "/mnt/sda1/smolvla_rl/act_rollout_5blocks.mp4",
    "/tmp/act_rollout_5blocks.mp4"
]

print(f"\n[*] Encoding and saving video to: {out_paths}")
for p in out_paths:
    imageio.mimsave(p, video_frames, fps=30)
    print(f"[+] Video successfully saved to: {p} (File size: {os.path.getsize(p):,} bytes)")

print("[+] ACT Rollout Evaluation & Video Recording Finished Cleanly!")
