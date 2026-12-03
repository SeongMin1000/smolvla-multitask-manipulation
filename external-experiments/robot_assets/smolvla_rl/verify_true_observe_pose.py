import os
import cv2
import mujoco
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET

scene_xml = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"

# 1. XML 내 wrist_camera를 실물 규격 마운트로 확정
tree = ET.parse(scene_xml)
root = tree.getroot()

for parent in root.iter():
    to_del = [c for c in parent.findall('camera') if 'wrist' in c.attrib.get('name', '').lower() or 'cam_' in c.attrib.get('name', '').lower()]
    for c in to_del:
        parent.remove(c)

target_body = None
for body in root.iter('body'):
    bname = body.attrib.get('name', '')
    if any(k in bname.lower() for k in ['wrist_roll', 'fixed_jaw', 'gripper']):
        target_body = body
        break

if target_body is None:
    target_body = list(root.iter('body'))[-1]

# 그리퍼 왼쪽 핑거가 걸치며 전방 작업대를 내려다보는 정상 화각 카메라
wrist_cam = ET.Element('camera', {
    'name': 'wrist_camera',
    'pos': '0.0 -0.05 0.05',
    'xyaxes': '1 0 0 0 0.7 -0.71',
    'fovy': '75'
})
target_body.append(wrist_cam)
tree.write(scene_xml, encoding='utf-8', xml_declaration=True)

# 2. MuJoCo 시뮬레이터 로드
model = mujoco.MjModel.from_xml_path(scene_xml)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=480, width=640)

# [교정된 Observe Pose] -> Shoulder Lift 부호를 반전시켜 팔을 상단으로 기립
CORRECT_OBSERVE_POSE = np.array([
    np.deg2rad(-0.97),
    np.deg2rad(87.43),   # +87.43도로 수정하여 상단 기립
    np.deg2rad(16.66),
    np.deg2rad(95.47),
    np.deg2rad(-97.03),
    np.deg2rad(26.85)
], dtype=np.float32)

data.qpos[:6] = CORRECT_OBSERVE_POSE
mujoco.mj_forward(model, data)

# 3. 3개 시점 렌더링 (Global View, Top Camera, Wrist Camera)
# 1) 전체 로봇 자세 확인용 Global 3인칭 뷰
scene_option = mujoco.MjvOption()
camera_global = mujoco.MjvCamera()
camera_global.type = mujoco.mjtCamera.mjCAMERA_FREE
camera_global.lookat = [0.0, 0.25, 0.15]
camera_global.distance = 1.0
camera_global.elevation = -25
camera_global.azimuth = 135

renderer.update_scene(data, camera=camera_global)
global_img = renderer.render().copy()
cv2.putText(global_img, "1. GLOBAL VIEW (Robot Stance)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# 2) Top Camera
renderer.update_scene(data, camera="top_camera")
top_img = renderer.render().copy()
cv2.putText(top_img, "2. TOP CAMERA", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# 3) Wrist Camera
renderer.update_scene(data, camera="wrist_camera")
wrist_img = renderer.render().copy()
cv2.putText(wrist_img, "3. WRIST CAMERA (High View)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

# 3분할 가로 결합 (1920 x 480)
triple_view = np.hstack([global_img, top_img, wrist_img])

out_file = "/tmp/true_observe_3views.png"
Image.fromarray(triple_view).save(out_file)
print(f"[+] 3분할 검증 이미지 저장 완료: {out_file}")

renderer.close()
