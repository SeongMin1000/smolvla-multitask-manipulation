import cv2
import torch
import mujoco
import numpy as np
from PIL import Image

xml_path = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"
model = mujoco.MjModel.from_xml_path(xml_path)
data = mujoco.MjData(model)

renderer = mujoco.Renderer(model, height=480, width=640)

# 1. 실물 측정 6-DoF Observe Pose (Degree -> Radian 변환)
OBSERVE_POSE_DEG = np.array([-0.97, -87.43, 16.66, 95.47, -7.03, 26.85], dtype=np.float32)
OBSERVE_POSE_RAD = np.deg2rad(OBSERVE_POSE_DEG)
print(f"[*] Configured Observe Pose (Radian): {np.round(OBSERVE_POSE_RAD, 4)}")

# 2. 5개 블록 무작위 배치 함수 (타겟 20x10cm 구역 제외, 6cm 겹침 방지)
def randomize_5blocks(model, data):
    block_names = ["block_red", "block_yellow", "block_wood", "block_green", "block_blue"]
    placed_positions = []
    
    for name in block_names:
        while True:
            # 작업 영역 내 샘플링 (X: -16cm ~ +16cm, Y: +16cm ~ +32cm)
            x = np.random.uniform(-0.16, 0.16)
            y = np.random.uniform(0.16, 0.32)
            
            # 목표 영역 (20cm x 10cm) 내부 제외
            if -0.10 <= x <= 0.10 and 0.25 <= y <= 0.35:
                continue
                
            # 다른 블록과 6cm 이상 이격
            if all(np.linalg.norm(np.array([x, y]) - np.array(p)) > 0.06 for p in placed_positions):
                placed_positions.append([x, y])
                break
        
        # 무작위 회전각 (Yaw: -pi ~ +pi)
        yaw = np.random.uniform(-np.pi, np.pi)
        qw = np.cos(yaw / 2.0)
        qz = np.sin(yaw / 2.0)
        
        jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{name}_joint")
        qpos_adr = model.jnt_qposadr[jnt_id]
        data.qpos[qpos_adr : qpos_adr + 7] = [x, y, 0.01, qw, 0.0, 0.0, qz]
        data.qvel[model.jnt_dofadr[jnt_id] : model.jnt_dofadr[jnt_id] + 6] = 0.0

# 3. 환경 리셋 실행
mujoco.mj_resetData(model, data)
data.qpos[:6] = OBSERVE_POSE_RAD
randomize_5blocks(model, data)
mujoco.mj_forward(model, data)

# 4. 카메라 렌더링 (Top Cam & Wrist Cam)
renderer.update_scene(data, camera="top_camera")
top_img = renderer.render()

renderer.update_scene(data, camera="wrist_camera")
wrist_img = renderer.render()

# 5. 합성 및 확인용 이미지 저장
combined = np.hstack([top_img, wrist_img]).copy()
cv2.putText(combined, "TOP CAMERA", (220, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
cv2.putText(combined, "WRIST CAMERA (Custom Pose)", (760, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)

Image.fromarray(combined).save("/tmp/custom_observe_view.png")
print("[+] Custom Observe Pose 렌더링 완료: /tmp/custom_observe_view.png")

try:
    renderer.close()
except:
    pass
