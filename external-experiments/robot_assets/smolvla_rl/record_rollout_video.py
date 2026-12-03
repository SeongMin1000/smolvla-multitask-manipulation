import os
import sys
import cv2
import json
import torch
import mujoco
import numpy as np
import imageio
from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer

# 1. GPU 디바이스 설정
device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"[*] Device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

xml_path = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

# 2. MuJoCo 480x640 EGL 렌더러
renderer = mujoco.Renderer(model, height=480, width=640)

# 3. SmolVLA LoRA 모델, 토크나이저 및 Pre/Post Processor 로드
MODEL_ID = "eslab1234/smolvla_task1_5blocks_v3_100ep_b64_50k_v1"
DATASET_ID = "eslab1234/task1_hybrid_5blocks_v3_100ep_merged"
TOKENIZER_ID = "HuggingFaceTB/SmolVLM-500M-Instruct"

print(f"[*] Loading SmolVLA Policy: {MODEL_ID}")
print(f"[*] Loading Base Tokenizer: {TOKENIZER_ID}")

tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_ID, trust_remote_code=True)

try:
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.factory import make_pre_post_processors
    from peft import PeftModel
except ImportError:
    from lerobot.common.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.common.policies.factory import make_pre_post_processors
    from peft import PeftModel

from huggingface_hub import hf_hub_download
import json

# 모델 설정 로드
config_path = hf_hub_download(MODEL_ID, "config.json")
with open(config_path) as f:
    cfg_dict = json.load(f)

cfg_dict.pop("type", None)
policy_cfg = SmolVLAConfig(**cfg_dict)

print(f"[*] Loading Base Policy: {policy_cfg.pretrained_path}")
base_policy = SmolVLAPolicy.from_pretrained(policy_cfg.pretrained_path)

print(f"[*] Attaching LoRA weights from: {MODEL_ID}")
policy = PeftModel.from_pretrained(base_policy, MODEL_ID)
policy.to(device)
policy.eval()

# 저장소의 Pre/Post Processor 자동 로드
print(f"[*] Loading Pre/Post Processor Pipelines from {MODEL_ID}")
preprocessor, postprocessor = make_pre_post_processors(
    policy_cfg=policy_cfg,
    pretrained_path=MODEL_ID
)
print("[+] SmolVLA LoRA Policy & Pre/Post-processors Loaded Successfully!")

# 사용자가 설정한 기본 Observe Pose (손목 세로 방향: -97.03도)
OBSERVE_POSE = np.array([
    np.deg2rad(-0.97),
    np.deg2rad(-87.43),
    np.deg2rad(16.66),
    np.deg2rad(95.47),
    np.deg2rad(-97.03),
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

    # 목표 구역(검은 테두리: X[0.18, 0.32], Y[-0.12, 0.12]) 외곽 +10cm 범위 무작위 배치
    placed = []
    for bname, adr in block_qpos_adrs:
        while True:
            zone = np.random.choice(['left', 'right', 'bottom', 'top'])
            if zone == 'left':     # 로봇 쪽
                rx = np.random.uniform(0.08, 0.165)
                ry = np.random.uniform(-0.20, 0.20)
            elif zone == 'right':  # 바깥 쪽
                rx = np.random.uniform(0.335, 0.42)
                ry = np.random.uniform(-0.20, 0.20)
            elif zone == 'bottom': # 하단
                rx = np.random.uniform(0.12, 0.38)
                ry = np.random.uniform(-0.22, -0.135)
            else:                  # 상단
                rx = np.random.uniform(0.12, 0.38)
                ry = np.random.uniform(0.135, 0.22)

            if any(np.hypot(rx - px, ry - py) < 0.055 for px, py in placed):
                continue

            placed.append((rx, ry))
            yaw = np.random.uniform(0, 2 * np.pi)
            quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)
            data.qpos[adr:adr+3] = [rx, ry, 0.015]
            data.qpos[adr+3:adr+7] = quat
            break

    mujoco.mj_forward(model, data)
    if policy is not None and hasattr(policy, "reset"):
        policy.reset()
    print(f"[+] Simulation Reset & Blocks Randomized (+10cm outer zone).")
    return placed

# 4. 시뮬레이터 초기화 및 블록 랜덤 배치
reset_and_randomize_blocks(model, data, policy)

# 5. 자연어 지시문 (실제 데이터셋 학습 프롬프트와 100% 일치)
task_instruction = "Pick up the 5 blocks in sequence (red, yellow, wood, green, blue), then place each at the target area."
tokenized = tokenizer(
    task_instruction,
    padding="max_length",
    max_length=48,
    truncation=True,
    return_tensors="pt"
)
lang_tokens = tokenized["input_ids"].to(device).long()
lang_mask = tokenized["attention_mask"].to(device).bool()

video_frames = []
total_steps = 900  # 30 FPS 기준 30초
print(f"[*] Recording Rollout Video ({total_steps} steps / 30 FPS = 30 seconds)...")

# 타겟 블록(block_red) ID 추적
red_block_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "block_red")

for step in range(total_steps):
    # 렌더링 (Top & Wrist)
    renderer.update_scene(data, camera="top_camera")
    top_img = renderer.render()

    renderer.update_scene(data, camera="wrist_camera")
    wrist_img = renderer.render()

    block_pos = data.xpos[red_block_body_id]
    is_lifted = block_pos[2] > 0.025

    # 1) 관절 각도 변환 (MuJoCo Radian -> Degrees)
    joint_state_deg = np.rad2deg(data.qpos[:6]).astype(np.float32)

    raw_batch = {
        "observation.images.top": torch.from_numpy(top_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
        "observation.images.wrist": torch.from_numpy(wrist_img).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
        "observation.state": torch.from_numpy(joint_state_deg).unsqueeze(0).float(),
        "task": task_instruction,
    }

    # 2) Preprocessor 적용 (State Mean/Std Normalize & Tokenization)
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

    # 5) Degrees -> Radians 변환 후 MuJoCo Actuator 제어 적용
    action_rad = np.deg2rad(action_deg).astype(np.float32)
    data.ctrl[:6] = action_rad
    mujoco.mj_step(model, data)

    # Top Cam과 Wrist Cam 좌우 결합 및 HUD 오버레이
    combined = np.hstack([top_img, wrist_img]).copy()

    cv2.putText(combined, f"Task: {task_instruction}", (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
    cv2.putText(combined, f"Step: {step+1:03d}/{total_steps} (30 FPS)", (20, 65), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.putText(combined, f"Red Block: [{block_pos[0]:.2f}, {block_pos[1]:.2f}, {block_pos[2]:.3f}]", (20, 95), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    status_text = "LIFTED / GRASPED" if is_lifted else "ON FLOOR"
    status_color = (0, 255, 0) if is_lifted else (0, 165, 255)
    cv2.putText(combined, f"Status: {status_text}", (20, 125), cv2.FONT_HERSHEY_SIMPLEX, 0.6, status_color, 2)
    cv2.putText(combined, "[ TOP CAMERA ]", (240, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
    cv2.putText(combined, "[ WRIST CAMERA ]", (880, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    video_frames.append(combined)

    if (step + 1) % 60 == 0:
        print(f" - Progress: {step+1:03d}/{total_steps} frames | Block Z: {block_pos[2]:.4f}m ({status_text}) | Action (Deg): {np.round(action_deg, 1)}")

# 비디오 저장 (30 FPS)
out_paths = ["/tmp/smolvla_rollout.mp4", "/mnt/sda1/smolvla_rl/smolvla_rollout.mp4"]
for p in out_paths:
    imageio.mimsave(p, video_frames, fps=30)
    print(f"[+] Video successfully saved to: {p}")

try:
    renderer.close()
except Exception:
    pass
del renderer
import gc
gc.collect()
print("[+] Recording Finished Cleanly.")
