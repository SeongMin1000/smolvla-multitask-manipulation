import os
import sys
import json
import torch
import mujoco
import numpy as np
from PIL import Image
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

# 3. LeRobot SmolVLA Policy, Tokenizer 및 Pre/Post Processor 로드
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
print("[+] SmolVLAPolicy & Pre/Post-processors Loaded Successfully!")

# 사용자가 설정한 기본 Observe Pose (손목 세로 방향: -97.03도)
OBSERVE_POSE = np.array([
    np.deg2rad(-0.97),
    np.deg2rad(-87.43),
    np.deg2rad(16.66),
    np.deg2rad(95.47),
    np.deg2rad(-97.03),
    np.deg2rad(26.85)
], dtype=np.float32)

# 4. Observation 추출 함수 (State를 Degree 단위로 변환)
def get_observation(model, data, renderer):
    renderer.update_scene(data, camera="top_camera")
    top_img = renderer.render()

    renderer.update_scene(data, camera="wrist_camera")
    wrist_img = renderer.render()

    joint_state_deg = np.rad2deg(data.qpos[:6]).astype(np.float32)

    return {
        "observation.images.top": top_img,
        "observation.images.wrist": wrist_img,
        "observation.state": joint_state_deg
    }

OBSERVE_POSE = np.array([
    np.deg2rad(-0.97),
    np.deg2rad(-87.43),
    np.deg2rad(16.66),
    np.deg2rad(95.47),
    np.deg2rad(-97.03),
    np.deg2rad(26.85)
], dtype=np.float32)

# 5. 시뮬레이터 및 정책 초기화 + 블록 랜덤 배치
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

# 6. 언어 지시문 (실제 데이터셋 학습 프롬프트와 100% 일치)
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

print(f"[*] Task Tokenized: '{task_instruction}' (Mask dtype: {lang_mask.dtype})")

# 7. 실제 SmolVLA 정책 제어 루프 실행 (Rollout Test)
reset_and_randomize_blocks(model, data, policy)
frames_top = []
frames_wrist = []

print(f"[*] Running Real SmolVLA Policy Inference (Total 50 Steps)...")

for step in range(50):
    obs = get_observation(model, data, renderer)
    frames_top.append(obs["observation.images.top"])
    frames_wrist.append(obs["observation.images.wrist"])

    raw_batch = {
        "observation.images.top": torch.from_numpy(obs["observation.images.top"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
        "observation.images.wrist": torch.from_numpy(obs["observation.images.wrist"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
        "observation.state": torch.from_numpy(obs["observation.state"]).unsqueeze(0).float(),
        "task": task_instruction,
    }

    # 1) Preprocessor 적용 (State Normalize & Tokenization)
    batch = preprocessor(raw_batch)
    for k in batch:
        if isinstance(batch[k], torch.Tensor):
            batch[k] = batch[k].to(device)

    # 2) Policy 추론 (Normalized Action)
    with torch.no_grad():
        action_norm = policy.select_action(batch)

    # 3) Postprocessor 적용 (Unnormalize Action -> Degrees)
    action_deg_tensor = postprocessor(action_norm.cpu().unsqueeze(0))
    action_deg = action_deg_tensor.squeeze(0).numpy()[:6]

    # 4) Degrees -> Radians 변환 후 MuJoCo Actuator 적용
    action_rad = np.deg2rad(action_deg).astype(np.float32)
    data.ctrl[:6] = action_rad
    mujoco.mj_step(model, data)

    if (step + 1) % 10 == 0 or step == 0:
        print(f" - Step {step+1:02d}/50 | State(deg): {np.round(np.rad2deg(data.qpos[:6]), 1)} | Action(deg): {np.round(action_deg, 1)}")

# 8. 최종 결과 저장 및 렌더러 안전 종료
Image.fromarray(frames_top[-1]).save("/tmp/sim_rollout_top.png")
Image.fromarray(frames_wrist[-1]).save("/tmp/sim_rollout_wrist.png")
print("[+] Rollout Finished Successfully! Outputs: /tmp/sim_rollout_top.png, /tmp/sim_rollout_wrist.png")

renderer.close()
del renderer
