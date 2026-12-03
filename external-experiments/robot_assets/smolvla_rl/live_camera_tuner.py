"""SO-101 Real-Time Camera Tuner (Top & Wrist).

Full keyboard control with instant visual feedback on every key press!
- [Tab]: Switch editing mode between [TOP CAMERA] and [WRIST CAMERA]
- [A / D] or [← / →]: Left / Right
- [W / S] or [↑ / ↓]: Forward / Backward (or Pitch Angle)
- [R / F]: Height Up / Down
- [Z / X]: Zoom In / Zoom Out (FOV)
- [O]: Toggle 2x2 side-by-side comparison with real photos!
- [Space]: Randomize 5 blocks
- [Enter] or [K]: Save to XML files permanently!
- [Q] or [Esc]: Exit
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

# 5 blocks setup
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

# Camera state
top_pos = [0.4200, 0.0000, 0.5400]
top_lookat = [0.1800, 0.0000, 0.0150]
top_fov = 52.0

wrist_ly = -0.0550
wrist_lz = 0.0150
wrist_tx = 0.2600
wrist_tz = -0.0100
wrist_fov = 70.0

active_mode = "TOP"  # "TOP" or "WRIST"
overlay_mode = False
saved_msg = ""
saved_time = 0

WIN_NAME = "SO-101 Camera Tuner"
cv2.namedWindow(WIN_NAME, cv2.WINDOW_AUTOSIZE)

def save_to_xmls():
    global saved_msg, saved_time
    # 1. Top camera
    cam_pos = np.array(top_pos)
    forward = np.array(top_lookat) - cam_pos
    forward /= np.linalg.norm(forward)
    right = np.array([0.0, 1.0, 0.0])
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    top_pos_str = f"{cam_pos[0]:.4f} {cam_pos[1]:.4f} {cam_pos[2]:.4f}"
    top_xyaxes_str = f"{right[0]:.4f} {right[1]:.4f} {right[2]:.4f} {up[0]:.4f} {up[1]:.4f} {up[2]:.4f}"

    tree_s = ET.parse(SCENE_XML)
    for c in tree_s.getroot().iter('camera'):
        if c.attrib.get('name') == 'top_camera':
            c.set('pos', top_pos_str)
            c.set('xyaxes', top_xyaxes_str)
            c.set('fovy', str(int(top_fov)))
    tree_s.write(SCENE_XML)

    # 2. Wrist camera
    gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'gripper')
    R_w_g = data.xmat[gripper_id].reshape(3, 3)
    p_w_g = data.xpos[gripper_id]
    p_cam_w = p_w_g + R_w_g @ np.array([0.0, wrist_ly, wrist_lz])
    forward_w = np.array([wrist_tx, -0.01, wrist_tz]) - p_cam_w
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

    tree_c = ET.parse(CALIB_XML)
    for c in tree_c.getroot().iter('camera'):
        if c.attrib.get('name') == 'wrist_camera':
            c.set('pos', wrist_pos_str)
            c.set('xyaxes', wrist_xyaxes_str)
            c.set('fovy', str(int(wrist_fov)))
    tree_c.write(CALIB_XML)

    saved_msg = "SAVED TO XML (scene_5blocks.xml & so101_new_calib.xml)!"
    saved_time = time.time()
    print("\n" + "=" * 65)
    print(f"💾 [저장 완료!] XML 파일에 카메라 파라미터가 영구 저장되었습니다:")
    print(f" • Top Camera: pos='{top_pos_str}' fovy='{int(top_fov)}'")
    print(f" • Wrist Camera: pos='{wrist_pos_str}' fovy='{int(wrist_fov)}'")
    print("=" * 65 + "\n")

print("=" * 70)
print("🎥 [SO-101 실시간 카메라 튜너]")
print(" • [Tab] 키: [TOP 카메라 조절 모드] <-> [WRIST 카메라 조절 모드] 전환")
print(" • [W / S] 또는 [↑ / ↓]: 전/후 위치 (또는 각도) 조절")
print(" • [A / D] 또는 [← / →]: 좌/우 위치 조절")
print(" • [R / F]: 높이(Z) 올리기 / 내리기")
print(" • [Z / X]: 줌 아웃 / 줌 인 (FOV)")
print(" • [O] 키: 실물 사진과 2x2 비교 모드 토글")
print(" • [Space] 키: 블록 5개 재배치")
print(" • [Enter] 또는 [K]: 현재 설정 XML 파일에 즉시 영구 저장 💾")
print(" • [Q] 또는 [Esc]: 종료")
print("=" * 70)

while True:
    # 1. Update Top Camera in XML & memory
    cam_pos = np.array(top_pos)
    forward = np.array(top_lookat) - cam_pos
    forward /= np.linalg.norm(forward)
    right = np.array([0.0, 1.0, 0.0])
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    top_pos_str = f"{cam_pos[0]:.4f} {cam_pos[1]:.4f} {cam_pos[2]:.4f}"
    top_xyaxes_str = f"{right[0]:.4f} {right[1]:.4f} {right[2]:.4f} {up[0]:.4f} {up[1]:.4f} {up[2]:.4f}"

    top_cam_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_CAMERA, "top_camera")
    if top_cam_id != -1:
        tree_s = ET.parse(SCENE_XML)
        for c in tree_s.getroot().iter('camera'):
            if c.attrib.get('name') == 'top_camera':
                c.set('pos', top_pos_str)
                c.set('xyaxes', top_xyaxes_str)
                c.set('fovy', str(int(top_fov)))
        tree_s.write(SCENE_XML)

    # 2. Update Wrist Camera in XML & memory
    gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'gripper')
    R_w_g = data.xmat[gripper_id].reshape(3, 3)
    p_w_g = data.xpos[gripper_id]
    p_cam_w = p_w_g + R_w_g @ np.array([0.0, wrist_ly, wrist_lz])
    forward_w = np.array([wrist_tx, -0.01, wrist_tz]) - p_cam_w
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

    tree_c = ET.parse(CALIB_XML)
    for c in tree_c.getroot().iter('camera'):
        if c.attrib.get('name') == 'wrist_camera':
            c.set('pos', wrist_pos_str)
            c.set('xyaxes', wrist_xyaxes_str)
            c.set('fovy', str(int(wrist_fov)))
    tree_c.write(CALIB_XML)

    # Reload model
    model = mujoco.MjModel.from_xml_path(SCENE_XML)
    data = mujoco.MjData(model)
    renderer = mujoco.Renderer(model, height=480, width=640)
    reset_env()

    # Render Top and Wrist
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
        
        # Draw active mode frame
        if active_mode == "TOP":
            cv2.rectangle(disp, (0, 0), (640, 480), (0, 255, 0), 4)
            cv2.putText(disp, ">>> [ TOP CAMERA EDITING ] <<<", (160, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 0), 2)
            cv2.putText(disp, f"Pos: [{top_pos[0]:.2f}, {top_pos[1]:.2f}, {top_pos[2]:.2f}] | FOV: {int(top_fov)}", (20, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
            cv2.putText(disp, "[ WRIST CAMERA ]", (860, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 150, 150), 2)
        else:
            cv2.rectangle(disp, (640, 0), (1280, 480), (0, 255, 255), 4)
            cv2.putText(disp, "[ TOP CAMERA ]", (220, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (150, 150, 150), 2)
            cv2.putText(disp, ">>> [ WRIST CAMERA EDITING ] <<<", (780, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 255), 2)
            cv2.putText(disp, f"Offset: [LY={wrist_ly*1000:.1f}mm, LZ={wrist_lz*1000:.1f}mm] | FOV: {int(wrist_fov)}", (660, 460), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)

        # Help bar at top
        cv2.putText(disp, "Keys: [Tab] Switch Cam | [W/S/A/D] Move | [R/F] Height | [Z/X] Zoom | [Enter] Save | [Space] Randomize", (20, 440), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    if saved_msg and (time.time() - saved_time < 3.0):
        cv2.rectangle(disp, (300, 150), (980, 210), (0, 160, 0), -1)
        cv2.putText(disp, saved_msg, (320, 190), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)

    cv2.imshow(WIN_NAME, disp)
    key = cv2.waitKey(0) & 0xFF  # Wait for next keypress

    if key in (27, ord('q'), ord('Q')):
        break
    elif key == 9:  # Tab key
        active_mode = "WRIST" if active_mode == "TOP" else "TOP"
        print(f"🔄 조절 대상 전환: [{active_mode} CAMERA]")
    elif key == ord(' '):
        randomize_blocks()
        print("🎲 [블록 재배치 완료]")
    elif key in (ord('o'), ord('O')):
        overlay_mode = not overlay_mode
        print(f"🖼️ 2x2 실물 사진 비교 모드: {'ON' if overlay_mode else 'OFF'}")
    elif key in (10, 13, ord('k'), ord('K'), ord('s'), ord('S')):  # Enter or S or K
        save_to_xmls()
    else:
        # Move active camera
        step = 0.02
        if active_mode == "TOP":
            if key in (ord('w'), ord('W'), 82):    # Forward
                top_pos[0] -= step
            elif key in (ord('s'), ord('S'), 84):  # Backward
                top_pos[0] += step
            elif key in (ord('a'), ord('A'), 81):  # Left
                top_pos[1] -= step
            elif key in (ord('d'), ord('D'), 83):  # Right
                top_pos[1] += step
            elif key in (ord('r'), ord('R')):      # Up
                top_pos[2] += step
            elif key in (ord('f'), ord('F')):      # Down
                top_pos[2] = max(0.15, top_pos[2] - step)
            elif key in (ord('z'), ord('Z')):      # Zoom out
                top_fov = min(90.0, top_fov + 2.0)
            elif key in (ord('x'), ord('X')):      # Zoom in
                top_fov = max(30.0, top_fov - 2.0)
            print(f"📐 Top Cam -> Pos: [{top_pos[0]:.2f}, {top_pos[1]:.2f}, {top_pos[2]:.2f}], FOV: {int(top_fov)}°")
        else:
            if key in (ord('w'), ord('W'), 82):
                wrist_ly += 0.003
            elif key in (ord('s'), ord('S'), 84):
                wrist_ly -= 0.003
            elif key in (ord('r'), ord('R')):
                wrist_lz += 0.003
            elif key in (ord('f'), ord('F')):
                wrist_lz -= 0.003
            elif key in (ord('z'), ord('Z')):
                wrist_fov = min(95.0, wrist_fov + 2.0)
            elif key in (ord('x'), ord('X')):
                wrist_fov = max(45.0, wrist_fov - 2.0)
            print(f"🦾 Wrist Cam -> Offset: [LY={wrist_ly*1000:.1f}mm, LZ={wrist_lz*1000:.1f}mm], FOV: {int(wrist_fov)}°")

cv2.destroyAllWindows()
