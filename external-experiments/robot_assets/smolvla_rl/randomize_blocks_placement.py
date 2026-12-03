import os
import cv2
import mujoco
import numpy as np
from PIL import Image

scene_xml = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"

# 1. MuJoCo 모델 로드
model = mujoco.MjModel.from_xml_path(scene_xml)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=480, width=640)

# Observe Pose 적용
OBSERVE_POSE = np.array([
    np.deg2rad(-0.97),
    np.deg2rad(-87.43),
    np.deg2rad(16.66),
    np.deg2rad(95.47),
    np.deg2rad(-97.03),
    np.deg2rad(26.85)
], dtype=np.float32)

data.qpos[:6] = OBSERVE_POSE

# 2. 블록 바디 및 Freejoint 자동 매칭
block_body_names = []
for i in range(model.nbody):
    bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    if bname and 'block' in bname.lower():
        block_body_names.append(bname)

print(f"[*] 검출된 블록 목록: {block_body_names}")

# 3. +8cm 외곽 범위 Rejection Sampling (겹침 방지)
# Target Box: X[-0.10, 0.10], Y[0.20, 0.30]
# Outer Zone: X[-0.18, 0.18], Y[0.12, 0.38]
placed_positions = []
np.random.seed(None)  # 매 실행마다 새로운 시드

for bname in block_body_names:
    body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
    jnt_adr = model.body_jntadr[body_id]
    qpos_adr = model.jnt_qposadr[jnt_adr]
    
    while True:
        # +8cm 범위 내 균일 샘플링
        rand_x = np.random.uniform(-0.18, 0.18)
        rand_y = np.random.uniform(0.12, 0.38)
        
        # 지정 영역(내부) 침범 검사 (마진 2cm 포함)
        if -0.11 <= rand_x <= 0.11 and 0.19 <= rand_y <= 0.31:
            continue
            
        # 기존 배치된 블록과의 거리 검사 (최소 6.5cm 간격)
        overlap = False
        for px, py in placed_positions:
            dist = np.hypot(rand_x - px, rand_y - py)
            if dist < 0.065:
                overlap = True
                break
        if not overlap:
            placed_positions.append((rand_x, rand_y))
            
            # 무작위 Yaw 회전 쿼터니언 계산
            yaw = np.random.uniform(0, 2 * np.pi)
            quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)
            
            # qpos 반영 (x, y, z=0.01, qw, qx, qy, qz)
            data.qpos[qpos_adr:qpos_adr+3] = [rand_x, rand_y, 0.01]
            data.qpos[qpos_adr+3:qpos_adr+7] = quat
            break

# 물리 엔진 및 기구학 갱신
mujoco.mj_forward(model, data)
print(f"[+] 5개 블록 무작위 배치 완료: {placed_positions}")

# 4. 3분할 렌더링 (Global View, Top View, Wrist View)
# 1) Global View
camera_global = mujoco.MjvCamera()
camera_global.type = mujoco.mjtCamera.mjCAMERA_FREE
camera_global.lookat = [0.0, 0.22, 0.15]
camera_global.distance = 0.95
camera_global.elevation = -25
camera_global.azimuth = 140

renderer.update_scene(data, camera=camera_global)
global_img = renderer.render().copy()
cv2.putText(global_img, "1. GLOBAL VIEW", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# 2) Top Camera
renderer.update_scene(data, camera="top_camera")
top_img = renderer.render().copy()
cv2.putText(top_img, "2. TOP CAMERA", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# 3) Wrist Camera
renderer.update_scene(data, camera="wrist_camera")
wrist_img = renderer.render().copy()
cv2.putText(wrist_img, "3. WRIST CAMERA", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

triple_view = np.hstack([global_img, top_img, wrist_img])

out_file = "/tmp/random_blocks_observe_3views.png"
Image.fromarray(triple_view).save(out_file)
print(f"[+] 무작위 배치 3분할 검증 렌더링 저장: {out_file}")

renderer.close()
