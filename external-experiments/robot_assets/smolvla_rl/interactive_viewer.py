"""Interactive MuJoCo Viewer with Keyboard Controls & Valid Camera Clamping.

- Keyboard Controls:
  • Arrow Keys (← / → / ↑ / ↓): Rotate 3D camera angle
  • W / S / A / D: Move camera position (Forward / Backward / Left / Right)
  • R / F (or Q / E): Move camera Height (Up / Down)
  • Z / X (or + / -): Zoom In / Out
  • [K] or [Enter] or [S]: Save current camera directly to scene_5blocks.xml!
  • [Space]: Randomize 5 blocks
"""

import time
import math
import xml.etree.ElementTree as ET
import mujoco
import mujoco.viewer
import numpy as np

SCENE_XML = "/mnt/sda1/smolvla_rl/lerobot/scene_5blocks.xml"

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

def get_current_camera_params(cam):
    az = math.radians(cam.azimuth)
    el = math.radians(cam.elevation)
    d = cam.distance
    
    cx = cam.lookat[0] + d * math.cos(el) * math.sin(az)
    cy = cam.lookat[1] - d * math.cos(el) * math.cos(az)
    cz = max(0.15, cam.lookat[2] + d * math.sin(el))  # Always keep above floor!
    cam_pos = np.array([cx, cy, cz])
    
    lookat = np.array([cam.lookat[0], cam.lookat[1], max(0.01, cam.lookat[2])])
    forward = lookat - cam_pos
    forward /= np.linalg.norm(forward)
    
    up_hint = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, up_hint)
    if np.linalg.norm(right) < 1e-4:
        right = np.array([0.0, 1.0, 0.0])
    else:
        right /= np.linalg.norm(right)
        
    up = np.cross(right, forward)
    up /= np.linalg.norm(up)
    
    pos_str = f"{cam_pos[0]:.4f} {cam_pos[1]:.4f} {cam_pos[2]:.4f}"
    xyaxes_str = f"{right[0]:.4f} {right[1]:.4f} {right[2]:.4f} {up[0]:.4f} {up[1]:.4f} {up[2]:.4f}"
    fovy_str = "52"
    
    return pos_str, xyaxes_str, fovy_str

def save_to_scene_xml(cam):
    pos_str, xyaxes_str, fovy_str = get_current_camera_params(cam)
    tree = ET.parse(SCENE_XML)
    root = tree.getroot()
    found = False
    for c in root.iter('camera'):
        if c.attrib.get('name') == 'top_camera':
            c.set('pos', pos_str)
            c.set('xyaxes', xyaxes_str)
            c.set('fovy', fovy_str)
            found = True
            break
    if found:
        tree.write(SCENE_XML)
        print("\n" + "=" * 60)
        print(f"💾 [저장 완료!] 현재 시점이 scene_5blocks.xml의 top_camera에 저장되었습니다:")
        print(f'   <camera name="top_camera" pos="{pos_str}" xyaxes="{xyaxes_str}" fovy="{fovy_str}" />')
        print("=" * 60 + "\n")

viewer_ref = None

def key_callback(keycode):
    global viewer_ref
    if viewer_ref is None:
        return
    
    cam = viewer_ref.cam
    step_deg = 5.0
    step_m = 0.03
    
    if keycode == 262:    # Right arrow
        cam.azimuth += step_deg
    elif keycode == 263:  # Left arrow
        cam.azimuth -= step_deg
    elif keycode == 265:  # Up arrow
        cam.elevation = min(-10.0, cam.elevation + step_deg)
    elif keycode == 264:  # Down arrow
        cam.elevation = max(-85.0, cam.elevation - step_deg)
    elif keycode in (ord('w'), ord('W')):
        cam.lookat[0] += step_m
    elif keycode in (ord('s'), ord('S')):
        save_to_scene_xml(cam)
    elif keycode in (ord('a'), ord('A')):
        cam.lookat[1] -= step_m
    elif keycode in (ord('d'), ord('D')):
        cam.lookat[1] += step_m
    elif keycode in (ord('r'), ord('R'), ord('q'), ord('Q')):
        cam.lookat[2] = min(0.3, cam.lookat[2] + step_m)
    elif keycode in (ord('f'), ord('F'), ord('e'), ord('E')):
        cam.lookat[2] = max(0.01, cam.lookat[2] - step_m)
    elif keycode in (ord('z'), ord('Z'), ord('-'), ord('_')):
        cam.distance = min(2.0, cam.distance + 0.05)
    elif keycode in (ord('x'), ord('X'), ord('='), ord('+')):
        cam.distance = max(0.3, cam.distance - 0.05)
    elif keycode in (ord('k'), ord('K'), 257):
        save_to_scene_xml(cam)
    elif keycode == 32:
        randomize_blocks()
        print("🎲 [블록 재배치 완료]")

print("=" * 70)
print("🎮 [SO-101 키보드 전용 뷰어 - 조명 및 높이 안전장치 완비]")
print(" • [← / →] 방향키: 좌우 회전")
print(" • [↑ / ↓] 방향키: 상하 각도 조절")
print(" • [W / A / D] 키: 전/후/좌/우 이동")
print(" • [R / F] 키: 높이 조절")
print(" • [Z / X] 키: 줌 아웃 / 줌 인")
print(" • [S] 키: 현재 시점 XML 파일에 즉시 영구 저장 💾")
print(" • [Space] 키: 블록 5개 재배치 🎲")
print("=" * 70)

with mujoco.viewer.launch_passive(model, data, key_callback=key_callback) as viewer:
    viewer_ref = viewer
    viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    viewer.cam.lookat[:] = [0.22, 0.0, 0.02]
    viewer.cam.distance = 0.70
    viewer.cam.azimuth = 90.0
    viewer.cam.elevation = -52.0

    while viewer.is_running():
        step_start = time.time()
        data.ctrl[:6] = OBSERVE_POSE
        mujoco.mj_step(model, data)
        viewer.sync()
        time_until_next_step = model.opt.timestep * 16 - (time.time() - step_start)
        if time_until_next_step > 0:
            time.sleep(time_until_next_step)
