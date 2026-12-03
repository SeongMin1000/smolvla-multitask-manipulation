import cv2
import mujoco
import numpy as np
from PIL import Image

xml_path = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

renderer = mujoco.Renderer(model, height=480, width=640)

# [그리퍼 모터 180도 반전 적용된 6-DoF Observe Pose]
# Wrist Roll = -7.03 - 90.0 = -97.03 deg (-1.6935 rad)
OBSERVE_POSE_DEG = np.array([-0.97, -87.43, 16.66, 95.47, -7.03 - 90.0, 26.85], dtype=np.float32)
OBSERVE_POSE_RAD = np.deg2rad(OBSERVE_POSE_DEG)
print(f"[*] Calibrated Flipped Observe Pose (Radian): {np.round(OBSERVE_POSE_RAD, 4)}")

BLOCK_NAMES = ["block_red", "block_yellow", "block_wood", "block_green", "block_blue"]

def randomize_5blocks_robust(model, data):
    placed_positions = []
    for name in BLOCK_NAMES:
        body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, name)
        jnt_id = model.body_jntadr[body_id]
        qpos_adr = model.jnt_qposadr[jnt_id]
        dof_adr = model.jnt_dofadr[jnt_id]

        while True:
            x = np.random.uniform(-0.16, 0.16)
            y = np.random.uniform(0.15, 0.35)
            # 목표 구역 (20cm x 10cm) 제외
            if -0.10 <= x <= 0.10 and 0.25 <= y <= 0.35:
                continue
            if all(np.linalg.norm(np.array([x, y]) - np.array(p)) > 0.06 for p in placed_positions):
                placed_positions.append([x, y])
                break
        
        yaw = np.random.uniform(-np.pi, np.pi)
        qw = np.cos(yaw / 2.0)
        qz = np.sin(yaw / 2.0)

        data.qpos[qpos_adr : qpos_adr + 7] = [x, y, 0.01, qw, 0.0, 0.0, qz]
        data.qvel[dof_adr : dof_adr + 6] = 0.0

    mujoco.mj_forward(model, data)

# 환경 리셋 및 렌더링
mujoco.mj_resetData(model, data)
data.qpos[:6] = OBSERVE_POSE_RAD
randomize_5blocks_robust(model, data)
mujoco.mj_forward(model, data)

renderer.update_scene(data, camera="top_camera")
top_img = renderer.render()

renderer.update_scene(data, camera="wrist_camera")
wrist_img = renderer.render()

combined = np.hstack([top_img, wrist_img]).copy()
cv2.putText(combined, "TOP CAMERA", (220, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
cv2.putText(combined, "WRIST CAMERA (Flipped Motor Side)", (680, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)

Image.fromarray(combined).save("/tmp/horizontal_observe_flipped.png")
print("[+] 반전 정렬 완료 이미지 저장: /tmp/horizontal_observe_flipped.png")

renderer.close()
