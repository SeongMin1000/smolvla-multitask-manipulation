import os
import cv2
import mujoco
import numpy as np
from PIL import Image

scene_xml = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"

# 1. XML 읽기 전용 로드 (XML 파일 수정 없음)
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

# 2. 5개 블록 바디 및 qpos 주소 탐색
block_info = []
for i in range(model.nbody):
    bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    if bname and 'block' in bname.lower():
        jnt_adr = model.body_jntadr[i]
        qpos_adr = model.jnt_qposadr[jnt_adr]
        block_info.append((bname, qpos_adr))

print(f"[*] 검출된 블록 목록: {[b[0] for b in block_info]}")

# 3. 목표 구역(20x10cm) 상하좌우 +8cm 외곽 밴드 무작위 배치
placed_positions = []
np.random.seed(None)

for bname, qpos_adr in block_info:
    while True:
        # 외곽 +8cm 전체 영역 샘플링 (X: [-0.18, 0.18], Y: [0.12, 0.38])
        rand_x = np.random.uniform(-0.18, 0.18)
        rand_y = np.random.uniform(0.12, 0.38)
        
        # 목표 구역 내부(X: [-0.10, 0.10], Y: [0.20, 0.30]) 침범 검사 (마진 1.5cm)
        if -0.11 <= rand_x <= 0.11 and 0.19 <= rand_y <= 0.31:
            continue
            
        # 기존 블록들과의 거리 검사 (최소 6cm)
        overlap = False
        for px, py in placed_positions:
            dist = np.hypot(rand_x - px, rand_y - py)
            if dist < 0.060:
                overlap = True
                break
                
        if not overlap:
            placed_positions.append((rand_x, rand_y))
            
            # 무작위 Yaw 회전 쿼터니언 (바닥 수평 유지)
            yaw = np.random.uniform(0, 2 * np.pi)
            quat = np.array([np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)], dtype=np.float32)
            
            # qpos 반영 (x, y, z=0.015, qw, qx, qy, qz)
            data.qpos[qpos_adr:qpos_adr+3] = [rand_x, rand_y, 0.015]
            data.qpos[qpos_adr+3:qpos_adr+7] = quat
            break

# 물리 엔진 상태 갱신
mujoco.mj_forward(model, data)
print(f"[+] 5개 블록 상하좌우 +8cm 외곽 배치 완료: {placed_positions}")

# 4. 3분할 렌더링 검증
# 1) Global View
camera_global = mujoco.MjvCamera()
camera_global.type = mujoco.mjtCamera.mjCAMERA_FREE
camera_global.lookat = [0.0, 0.25, 0.10]
camera_global.distance = 0.95
camera_global.elevation = -30
camera_global.azimuth = 140

renderer.update_scene(data, camera=camera_global)
global_img = renderer.render().copy()
cv2.putText(global_img, "1. GLOBAL VIEW", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# 2) Top Camera
renderer.update_scene(data, camera="top_camera")
top_img = renderer.render().copy()
cv2.putText(top_img, "2. TOP CAMERA (Zone + 8cm)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# 3) Wrist Camera (기존 설정 그대로 렌더링)
renderer.update_scene(data, camera="wrist_camera")
wrist_img = renderer.render().copy()
cv2.putText(wrist_img, "3. WRIST CAMERA", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

triple_view = np.hstack([global_img, top_img, wrist_img])

out_file = "/tmp/blocks_outer_8cm_3views.png"
Image.fromarray(triple_view).save(out_file)
print(f"[+] 3분할 렌더링 저장 완료: {out_file}")

renderer.close()
