"""Dual Camera Live GUI Viewer for SO-101.

Displays both [TOP CAMERA] and [WRIST CAMERA] simultaneously side-by-side.
Provides interactive slider trackbars for adjusting camera position/FOV in real-time,
and saves directly to XML with [S] key.
"""

import os
os.environ["MUJOCO_GL"] = "egl"

import cv2
import time
import math
import xml.etree.ElementTree as ET
import mujoco
import numpy as np

SCENE_XML = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"
CALIB_XML = "/mnt/sda1/smolvla_rl/SO-ARM100/Simulation/SO101/so101_new_calib.xml"
REAL_TOP_PATH = "/mnt/sda1/smolvla_rl/cropped_physical_top.png"
REAL_WRIST_PATH = "/mnt/sda1/smolvla_rl/cropped_physical_wrist.png"

OBSERVE_POSE = np.array([
    np.deg2rad(-0.97),
    np.deg2rad(-87.43),
    np.deg2rad(16.66),
    np.deg2rad(95.47),
    np.deg2rad(-7.03),
    np.deg2rad(26.85)
], dtype=np.float32)

model = mujoco.MjModel.from_xml_path(SCENE_XML)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=480, width=640)

real_top = cv2.imread(REAL_TOP_PATH)
if real_top is None:
    real_top = np.zeros((480, 640, 3), dtype=np.uint8)

real_wrist = cv2.imread(REAL_WRIST_PATH)
if real_wrist is None:
    real_wrist = np.zeros((480, 640, 3), dtype=np.uint8)

# 5개 블록 조인트 주소 탐색
block_qpos_adrs = []
for i in range(model.nbody):
    bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, i)
    if bname and 'block' in bname.lower():
        jnt_adr = model.body_jntadr[i]
        block_qpos_adrs.append((bname, model.jnt_qposadr[jnt_adr]))

def randomize_blocks():
    placed = []
    for bname, adr in block_qpos_adrs:
        while True:
            zone = np.random.choice(['front', 'left', 'right', 'back'])
            if zone == 'front':
                rx = np.random.uniform(0.34, 0.40)
                ry = np.random.uniform(-0.12, 0.12)
            elif zone == 'back':
                rx = np.random.uniform(0.20, 0.24)
                ry = np.random.uniform(-0.14, 0.14)
            elif zone == 'left':
                rx = np.random.uniform(0.22, 0.36)
                ry = np.random.uniform(-0.18, -0.12)
            else:
                rx = np.random.uniform(0.22, 0.36)
                ry = np.random.uniform(0.12, 0.18)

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

def reset_env():
    mujoco.mj_resetData(model, data)
    data.qpos[:6] = OBSERVE_POSE
    data.ctrl[:6] = OBSERVE_POSE
    randomize_blocks()
    mujoco.mj_forward(model, data)

reset_env()

# Window setup
WIN_NAME = "SO-101 Dual Camera Live Viewer (Top & Wrist)"
cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)

def nothing(x):
    pass

# Sliders (Top Camera)
cv2.createTrackbar("Top X (cm)", WIN_NAME, 42, 80, nothing)
cv2.createTrackbar("Top Y (cm)", WIN_NAME, 20, 40, nothing)  # offset +20
cv2.createTrackbar("Top Z (cm)", WIN_NAME, 54, 90, nothing)
cv2.createTrackbar("Top FOV", WIN_NAME, 52, 85, nothing)

# Sliders (Wrist Camera)
cv2.createTrackbar("Wrist LY (mm)", WIN_NAME, 35, 100, nothing) # mapped: -90mm + val
cv2.createTrackbar("Wrist LZ (mm)", WIN_NAME, 65, 100, nothing) # mapped: -50mm + val
cv2.createTrackbar("Wrist FOV", WIN_NAME, 70, 95, nothing)

print("=" * 65)
print("🎥 [SO-101 듀얼 카메라 실시간 GUI 실행]")
print(" • 좌측: [Top Camera] 실시간 화면")
print(" • 우측: [Wrist Camera] 실시간 화면")
print(" • 상단 슬라이더: 탑뷰/손목뷰 위치 및 FOV 실시간 조절")
print(" • [O] 키: 실물 사진과 2x2 비교 모드 토글")
print(" • [Space] 키: 블록 5개 위치 랜덤 재배치")
print(" • [S] 키: 현재 맞춘 카메라 설정 XML 파일에 즉시 영구 저장 💾")
print(" • [Q] 또는 [Esc]: 종료")
print("=" * 65)

overlay_mode = False
saved_msg = ""
saved_time = 0

while True:
    # Read trackbars
    top_x = cv2.getTrackbarPos("Top X (cm)", WIN_NAME) / 100.0
    top_y = (cv2.getTrackbarPos("Top Y (cm)", WIN_NAME) - 20) / 100.0
    top_z = cv2.getTrackbarPos("Top Z (cm)", WIN_NAME) / 100.0
    top_fov = max(30, cv2.getTrackbarPos("Top FOV", WIN_NAME))

    wrist_ly = (-90 + cv2.getTrackbarPos("Wrist LY (mm)", WIN_NAME)) / 1000.0
    wrist_lz = (-50 + cv2.getTrackbarPos("Wrist LZ (mm)", WIN_NAME)) / 1000.0
    wrist_fov = max(45, cv2.getTrackbarPos("Wrist FOV", WIN_NAME))

    # 1. Update Top Camera
    cam_pos = np.array([top_x, top_y, top_z])
    lookat = np.array([0.18, 0.0, 0.015])
    forward = lookat - cam_pos
    forward /= np.linalg.norm(forward)
    right = np.array([0.0, 1.0, 0.0])
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    
    top_pos_str = f"{cam_pos[0]:.4f} {cam_pos[1]:.4f} {cam_pos[2]:.4f}"
    top_xyaxes_str = f"{right[0]:.4f} {right[1]:.4f} {right[2]:.4f} {up[0]:.4f} {up[1]:.4f} {up[2]:.4f}"

    # 2. Update Wrist Camera
    gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'gripper')
    R_w_g = data.xmat[gripper_id].reshape(3, 3)
    p_w_g = data.xpos[gripper_id]
    
    p_cam_w = p_w_g + R_w_g @ np.array([0.0, wrist_ly, wrist_lz])
    forward_w = np.array([0.26, -0.01, -0.01]) - p_cam_w
    forward_w /= np.linalg.norm(forward_w)
    up_hint_w = np.array([-0.30, 0.0, 0.95])
    up_hint_w /= np.linalg.norm(up_hint_w)
    right_w = np.cross(forward_w, up_hint_w)
    right_w /= np.linalg.norm(right_w)
    up_w = np.cross(right_w, forward_w)
    up_w /= np.linalg.norm(up_w)
    right_g = R_w_g.T @ right_w
    up_g = R_w_g.T @ up_w

    wrist_pos_str = f"0.0000 {wrist_ly:.4f} {wrist_lz:.4f}"
    wrist_xyaxes_str = f"{right_g[0]:.4f} {right_g[1]:.4f} {right_g[2]:.4f} {up_g[0]:.4f} {up_g[1]:.4f} {up_g[2]:.4f}"

    # Apply in memory model cameras
    top_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "top_camera")
    if top_cam_id != -1:
        model.cam_pos[top_cam_id] = cam_pos
        model.cam_fovy[top_cam_id] = top_fov

    wrist_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "wrist_camera")
    if wrist_cam_id != -1:
        model.cam_pos0[wrist_cam_id] = [0.0, wrist_ly, wrist_lz]
        model.cam_fovy[wrist_cam_id] = wrist_fov

    data.ctrl[:6] = OBSERVE_POSE
    mujoco.mj_forward(model, data)

    # Render both
    renderer.update_scene(data, camera="top_camera")
    top_img = renderer.render()

    renderer.update_scene(data, camera="wrist_camera")
    wrist_img = renderer.render()

    top_bgr = cv2.cvtColor(top_img, cv2.COLOR_RGB2BGR)
    wrist_bgr = cv2.cvtColor(wrist_img, cv2.COLOR_RGB2BGR)

    if overlay_mode:
        row1 = np.hstack([real_top, top_bgr])
        row2 = np.hstack([real_wrist, wrist_bgr])
        disp = np.vstack([row1, row2])
        cv2.putText(disp, "[REAL TOP]", (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(disp, "[SIM TOP]", (660, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(disp, "[REAL WRIST]", (20, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(disp, "[SIM WRIST]", (660, 520), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    else:
        disp = np.hstack([top_bgr, wrist_bgr])
        cv2.putText(disp, "[ TOP CAMERA (SIM) ]", (200, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
        cv2.putText(disp, "[ WRIST CAMERA (SIM) ]", (840, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    # Status Bar
    if saved_msg and (time.time() - saved_time < 3.0):
        cv2.rectangle(disp, (10, 10), (700, 50), (0, 150, 0), -1)
        cv2.putText(disp, saved_msg, (20, 38), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imshow(WIN_NAME, disp)
    key = cv2.waitKey(30) & 0xFF

    if key in (27, ord('q')):
        break
    elif key == ord(' '):
        randomize_blocks()
    elif key in (ord('o'), ord('O')):
        overlay_mode = not overlay_mode
    elif key in (ord('s'), ord('S')):
        # Save to XML
        tree_s = ET.parse(SCENE_XML)
        for c in tree_s.getroot().iter('camera'):
            if c.attrib.get('name') == 'top_camera':
                c.set('pos', top_pos_str)
                c.set('xyaxes', top_xyaxes_str)
                c.set('fovy', str(int(top_fov)))
        tree_s.write(SCENE_XML)

        tree_c = ET.parse(CALIB_XML)
        for c in tree_c.getroot().iter('camera'):
            if c.attrib.get('name') == 'wrist_camera':
                c.set('pos', wrist_pos_str)
                c.set('xyaxes', wrist_xyaxes_str)
                c.set('fovy', str(int(wrist_fov)))
        tree_c.write(CALIB_XML)

        saved_msg = "SAVED TO XML (scene_5blocks.xml & so101_new_calib.xml)!"
        saved_time = time.time()
        print(f"\n[+] Saved Top: pos='{top_pos_str}' fovy='{int(top_fov)}'")
        print(f"[+] Saved Wrist: pos='{wrist_pos_str}' fovy='{int(wrist_fov)}'\n")

cv2.destroyAllWindows()
