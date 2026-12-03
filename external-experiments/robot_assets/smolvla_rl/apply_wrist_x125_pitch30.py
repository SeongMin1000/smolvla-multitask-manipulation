import os
import cv2
import mujoco
import numpy as np
from PIL import Image
import xml.etree.ElementTree as ET

scene_xml = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"

# 1. XML 내 기존 임시 카메라 정리
tree = ET.parse(scene_xml)
root = tree.getroot()

for parent in root.iter():
    to_del = [c for c in parent.findall('camera') if any(k in c.attrib.get('name', '').lower() for k in ['wrist', 'cam_'])]
    for c in to_del:
        parent.remove(c)

target_body = None
for body in root.iter('body'):
    bname = body.attrib.get('name', '')
    if any(k in bname.lower() for k in ['wrist_roll', 'fixed_jaw', 'gripper']) and not bname.lower().startswith('block'):
        target_body = body
        break

if target_body is None:
    target_body = list(root.iter('body'))[-1]

# 2. X +2cm(0.125), Y(0.045), Z(0.300) 및 Pitch 30도(0.5000 0 0.8660) 단일 카메라 등록
final_wrist_cam = ET.Element('camera', {
    'name': 'wrist_camera',
    'pos': '0.125 0.045 0.300',
    'xyaxes': '0.0000 -1.0000 0.0000 0.5000 0.0000 0.8660',
    'fovy': '75'
})
target_body.append(final_wrist_cam)
tree.write(scene_xml, encoding='utf-8', xml_declaration=True)
print("[+] scene_5blocks.xml에 최종 wrist_camera 등록 완료 (pos: 0.125 0.045 0.300 / Pitch 30 deg)")

# 3. MuJoCo 시뮬레이터 로드 및 렌더링
model = mujoco.MjModel.from_xml_path(scene_xml)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=480, width=640)

# Observe Pose
OBSERVE_POSE = np.array([
    np.deg2rad(-0.97),
    np.deg2rad(-87.43),
    np.deg2rad(16.66),
    np.deg2rad(95.47),
    np.deg2rad(-97.03),
    np.deg2rad(26.85)
], dtype=np.float32)

data.qpos[:6] = OBSERVE_POSE
mujoco.mj_forward(model, data)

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

# 3) Final Wrist Camera
renderer.update_scene(data, camera="wrist_camera")
wrist_img = renderer.render().copy()
cv2.putText(wrist_img, "3. WRIST CAMERA (X:12.5cm, Pitch:30 deg)", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 0), 2)

triple_view = np.hstack([global_img, top_img, wrist_img])

out_file = "/tmp/final_wrist_p30_3views.png"
Image.fromarray(triple_view).save(out_file)
print(f"[+] 최종 반영 3분할 이미지 저장: {out_file}")

renderer.close()
