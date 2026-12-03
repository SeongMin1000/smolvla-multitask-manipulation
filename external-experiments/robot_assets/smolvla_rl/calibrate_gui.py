import os
os.environ["MUJOCO_GL"] = "egl"

import io
import base64
import xml.etree.ElementTree as ET
import numpy as np
import cv2
import mujoco
from flask import Flask, render_template_string, jsonify, request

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

app = Flask(__name__)

real_top_img = cv2.imread(REAL_TOP_PATH)
if real_top_img is None:
    real_top_img = np.zeros((480, 640, 3), dtype=np.uint8)

real_wrist_img = cv2.imread(REAL_WRIST_PATH)
if real_wrist_img is None:
    real_wrist_img = np.zeros((480, 640, 3), dtype=np.uint8)

# Global MuJoCo Model & Renderer
model = mujoco.MjModel.from_xml_path(SCENE_XML)
data = mujoco.MjData(model)
renderer = mujoco.Renderer(model, height=480, width=640)

def reset_sim_state():
    mujoco.mj_resetData(model, data)
    data.qpos[:6] = OBSERVE_POSE
    block_positions = {
        'block_blue': [0.26, -0.16, 0.015],
        'block_yellow': [0.26, 0.16, 0.015],
        'block_red': [0.38, 0.04, 0.015],
        'block_wood': [0.22, 0.12, 0.015],
        'block_green': [0.22, -0.12, 0.015],
    }
    for bname, pos in block_positions.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, bname)
        if bid != -1:
            jadr = model.jnt_qposadr[model.body_jntadr[bid]]
            data.qpos[jadr:jadr+3] = pos
    mujoco.mj_forward(model, data)

reset_sim_state()

state = {
    'top_cx': 0.42, 'top_cy': 0.00, 'top_cz': 0.54,
    'top_lx': 0.18, 'top_ly': 0.00, 'top_lz': 0.015,
    'top_fovy': 52.0,
    'wrist_lx': 0.000, 'wrist_ly': -0.055, 'wrist_lz': 0.015,
    'wrist_tx': 0.26, 'wrist_ty': -0.01, 'wrist_tz': -0.01,
    'wrist_fovy': 70.0
}

def img_to_base64(img_bgr):
    _, buffer = cv2.imencode('.jpg', img_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
    return base64.b64encode(buffer).decode('utf-8')

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="ko">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>SO-101 카메라 캘리브레이션 GUI</title>
    <style>
        * { box-sizing: border-box; margin: 0; padding: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }
        body { background-color: #121212; color: #e0e0e0; padding: 20px; }
        .header { display: flex; justify-content: space-between; align-items: center; margin-bottom: 20px; border-bottom: 1px solid #333; padding-bottom: 15px; }
        .header h1 { font-size: 22px; color: #4CAF50; }
        .btn { background: #4CAF50; color: white; border: none; padding: 10px 20px; border-radius: 6px; font-weight: bold; cursor: pointer; transition: 0.2s; }
        .btn:hover { background: #45a049; }
        .btn-save { background: #2196F3; }
        .btn-save:hover { background: #0b7dda; }
        .tabs { display: flex; gap: 10px; margin-bottom: 20px; }
        .tab-btn { background: #222; color: #aaa; border: 1px solid #444; padding: 10px 20px; border-radius: 6px; cursor: pointer; font-size: 15px; font-weight: bold; }
        .tab-btn.active { background: #333; color: #4CAF50; border-color: #4CAF50; }
        .main-container { display: grid; grid-template-columns: 1fr 380px; gap: 20px; }
        .view-panel { background: #1e1e1e; border-radius: 8px; padding: 15px; border: 1px solid #333; }
        .comparison-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }
        .img-card { position: relative; border-radius: 6px; overflow: hidden; background: #000; border: 1px solid #444; }
        .img-card img { width: 100%; display: block; }
        .img-label { position: absolute; top: 10px; left: 10px; background: rgba(0,0,0,0.7); color: #00ff00; padding: 4px 8px; border-radius: 4px; font-size: 12px; font-weight: bold; }
        .controls-panel { background: #1e1e1e; border-radius: 8px; padding: 20px; border: 1px solid #333; height: fit-content; }
        .slider-group { margin-bottom: 16px; }
        .slider-header { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 6px; }
        .slider-header span.val { color: #4CAF50; font-family: monospace; font-weight: bold; }
        input[type="range"] { width: 100%; accent-color: #4CAF50; cursor: pointer; }
        .xml-box { background: #0a0a0a; border: 1px solid #333; border-radius: 6px; padding: 10px; font-family: monospace; font-size: 11px; color: #88e0ff; margin-top: 15px; word-break: break-all; }
        .status-msg { margin-top: 10px; font-size: 13px; color: #4CAF50; text-align: center; min-height: 18px; }
    </style>
</head>
<body>
    <div class="header">
        <h1>🎥 SO-101 카메라 실시간 캘리브레이터</h1>
        <div>
            <button class="btn btn-save" onclick="saveToXML()">💾 XML 파일에 영구 저장</button>
        </div>
    </div>

    <div class="tabs">
        <button class="tab-btn active" id="tabTopBtn" onclick="switchTab('top')">📐 Top Camera (탑뷰 보정)</button>
        <button class="tab-btn" id="tabWristBtn" onclick="switchTab('wrist')">🦾 Wrist Camera (손목뷰 보정)</button>
    </div>

    <div class="main-container">
        <!-- View Area -->
        <div class="view-panel">
            <div class="comparison-grid">
                <div class="img-card">
                    <span class="img-label">[실물 캡처 사진]</span>
                    <img id="realImg" src="" alt="Real Image">
                </div>
                <div class="img-card">
                    <span class="img-label">[시뮬레이션 실시간 렌더링]</span>
                    <img id="simImg" src="" alt="Sim Render">
                </div>
            </div>
            <div class="xml-box" id="xmlBox">XML: 로딩 중...</div>
            <div class="status-msg" id="statusMsg"></div>
        </div>

        <!-- Controls Area -->
        <div class="controls-panel">
            <!-- Top Controls -->
            <div id="topControls">
                <h3 style="margin-bottom: 15px; color: #4CAF50; font-size: 15px;">Top Camera 파라미터</h3>
                <div class="slider-group">
                    <div class="slider-header"><span>카메라 전후 위치 (Pos X)</span><span class="val" id="val_top_cx">0.42</span></div>
                    <input type="range" id="top_cx" min="0.10" max="0.80" step="0.01" value="0.42" oninput="update('top')">
                </div>
                <div class="slider-group">
                    <div class="slider-header"><span>카메라 좌우 위치 (Pos Y)</span><span class="val" id="val_top_cy">0.00</span></div>
                    <input type="range" id="top_cy" min="-0.20" max="0.20" step="0.01" value="0.00" oninput="update('top')">
                </div>
                <div class="slider-group">
                    <div class="slider-header"><span>카메라 높이 (Pos Z)</span><span class="val" id="val_top_cz">0.54</span></div>
                    <input type="range" id="top_cz" min="0.20" max="0.90" step="0.01" value="0.54" oninput="update('top')">
                </div>
                <hr style="border: 0; border-top: 1px solid #333; margin: 15px 0;">
                <div class="slider-group">
                    <div class="slider-header"><span>주시점 전후 (LookAt X)</span><span class="val" id="val_top_lx">0.18</span></div>
                    <input type="range" id="top_lx" min="0.05" max="0.40" step="0.01" value="0.18" oninput="update('top')">
                </div>
                <div class="slider-group">
                    <div class="slider-header"><span>주시점 좌우 (LookAt Y)</span><span class="val" id="val_top_ly">0.00</span></div>
                    <input type="range" id="top_ly" min="-0.15" max="0.15" step="0.01" value="0.00" oninput="update('top')">
                </div>
                <div class="slider-group">
                    <div class="slider-header"><span>주시점 높이 (LookAt Z)</span><span class="val" id="val_top_lz">0.015</span></div>
                    <input type="range" id="top_lz" min="-0.10" max="0.15" step="0.005" value="0.015" oninput="update('top')">
                </div>
                <hr style="border: 0; border-top: 1px solid #333; margin: 15px 0;">
                <div class="slider-group">
                    <div class="slider-header"><span>화각 (FOVY)</span><span class="val" id="val_top_fovy">52°</span></div>
                    <input type="range" id="top_fovy" min="30" max="85" step="1" value="52" oninput="update('top')">
                </div>
            </div>

            <!-- Wrist Controls -->
            <div id="wristControls" style="display: none;">
                <h3 style="margin-bottom: 15px; color: #4CAF50; font-size: 15px;">Wrist Camera 파라미터 (그리퍼 로컬)</h3>
                <div class="slider-group">
                    <div class="slider-header"><span>로컬 좌우 오프셋 (LX)</span><span class="val" id="val_wrist_lx">0.000</span></div>
                    <input type="range" id="wrist_lx" min="-0.05" max="0.05" step="0.002" value="0.000" oninput="update('wrist')">
                </div>
                <div class="slider-group">
                    <div class="slider-header"><span>로컬 전후 오프셋 (LY)</span><span class="val" id="val_wrist_ly">-0.055</span></div>
                    <input type="range" id="wrist_ly" min="-0.09" max="0.02" step="0.002" value="-0.055" oninput="update('wrist')">
                </div>
                <div class="slider-group">
                    <div class="slider-header"><span>로컬 상하 오프셋 (LZ)</span><span class="val" id="val_wrist_lz">0.015</span></div>
                    <input type="range" id="wrist_lz" min="-0.05" max="0.06" step="0.002" value="0.015" oninput="update('wrist')">
                </div>
                <hr style="border: 0; border-top: 1px solid #333; margin: 15px 0;">
                <div class="slider-group">
                    <div class="slider-header"><span>목표 지향점 전후 (Target X)</span><span class="val" id="val_wrist_tx">0.26</span></div>
                    <input type="range" id="wrist_tx" min="0.10" max="0.45" step="0.01" value="0.26" oninput="update('wrist')">
                </div>
                <div class="slider-group">
                    <div class="slider-header"><span>목표 지향점 높이 (Target Z)</span><span class="val" id="val_wrist_tz">-0.01</span></div>
                    <input type="range" id="wrist_tz" min="-0.10" max="0.10" step="0.005" value="-0.01" oninput="update('wrist')">
                </div>
                <div class="slider-group">
                    <div class="slider-header"><span>화각 (FOVY)</span><span class="val" id="val_wrist_fovy">70°</span></div>
                    <input type="range" id="wrist_fovy" min="45" max="95" step="1" value="70" oninput="update('wrist')">
                </div>
            </div>
        </div>
    </div>

    <script>
        let currentTab = 'top';

        function switchTab(tab) {
            currentTab = tab;
            document.getElementById('tabTopBtn').classList.toggle('active', tab === 'top');
            document.getElementById('tabWristBtn').classList.toggle('active', tab === 'wrist');
            document.getElementById('topControls').style.display = tab === 'top' ? 'block' : 'none';
            document.getElementById('wristControls').style.display = tab === 'wrist' ? 'block' : 'none';
            update(tab);
        }

        function update(tab) {
            const params = {};
            const fields = [
                'top_cx', 'top_cy', 'top_cz', 'top_lx', 'top_ly', 'top_lz', 'top_fovy',
                'wrist_lx', 'wrist_ly', 'wrist_lz', 'wrist_tx', 'wrist_tz', 'wrist_fovy'
            ];
            fields.forEach(f => {
                const el = document.getElementById(f);
                if (el) {
                    params[f] = parseFloat(el.value);
                    const valEl = document.getElementById('val_' + f);
                    if (valEl) valEl.innerText = f.includes('fovy') ? el.value + '°' : el.value;
                }
            });

            params['active_tab'] = currentTab;

            fetch('/render', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify(params)
            })
            .then(res => res.json())
            .then(data => {
                document.getElementById('realImg').src = 'data:image/jpeg;base64,' + data.real_img;
                document.getElementById('simImg').src = 'data:image/jpeg;base64,' + data.sim_img;
                document.getElementById('xmlBox').innerText = data.xml_snippet;
            });
        }

        function saveToXML() {
            fetch('/save', { method: 'POST' })
            .then(res => res.json())
            .then(data => {
                const msg = document.getElementById('statusMsg');
                msg.innerText = data.msg;
                setTimeout(() => { msg.innerText = ''; }, 3000);
            });
        }

        // Init
        update('top');
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

@app.route('/render', methods=['POST'])
def render_view():
    global state, model, data, renderer
    req = request.json
    for k in req:
        if k in state:
            state[k] = float(req[k])

    active_tab = req.get('active_tab', 'top')

    if active_tab == 'top':
        # Render Top Camera
        cam_pos = np.array([state['top_cx'], state['top_cy'], state['top_cz']])
        lookat = np.array([state['top_lx'], state['top_ly'], state['top_lz']])
        forward = lookat - cam_pos
        forward /= np.linalg.norm(forward)
        
        right = np.array([0.0, 1.0, 0.0])
        up = np.cross(right, forward)
        up /= np.linalg.norm(up)
        
        xyaxes_str = f"{right[0]:.4f} {right[1]:.4f} {right[2]:.4f} {up[0]:.4f} {up[1]:.4f} {up[2]:.4f}"
        pos_str = f"{cam_pos[0]:.4f} {cam_pos[1]:.4f} {cam_pos[2]:.4f}"
        fovy_str = str(int(state['top_fovy']))
        
        tree_s = ET.parse(SCENE_XML)
        root_s = tree_s.getroot()
        for cam in root_s.iter('camera'):
            if cam.attrib.get('name') == 'top_camera':
                cam.set('pos', pos_str)
                cam.set('xyaxes', xyaxes_str)
                cam.set('fovy', fovy_str)
        tree_s.write(SCENE_XML)

        model = mujoco.MjModel.from_xml_path(SCENE_XML)
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=480, width=640)
        reset_sim_state()

        renderer.update_scene(data, camera='top_camera')
        sim_rgb = renderer.render()
        sim_bgr = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR)

        xml_snip = f'<camera name="top_camera" pos="{pos_str}" xyaxes="{xyaxes_str}" fovy="{fovy_str}" />'
        return jsonify({
            'real_img': img_to_base64(real_top_img),
            'sim_img': img_to_base64(sim_bgr),
            'xml_snippet': xml_snip
        })

    else:
        # Render Wrist Camera
        gripper_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, 'gripper')
        R_w_g = data.xmat[gripper_id].reshape(3, 3)
        p_w_g = data.xpos[gripper_id]

        lx, ly, lz = state['wrist_lx'], state['wrist_ly'], state['wrist_lz']
        tx, ty, tz = state['wrist_tx'], state.get('wrist_ty', -0.01), state['wrist_tz']
        fovy_str = str(int(state['wrist_fovy']))

        p_cam_w = p_w_g + R_w_g @ np.array([lx, ly, lz])
        forward_w = np.array([tx, ty, tz]) - p_cam_w
        forward_w /= np.linalg.norm(forward_w)

        up_hint_w = np.array([-0.30, 0.0, 0.95])
        up_hint_w /= np.linalg.norm(up_hint_w)

        right_w = np.cross(forward_w, up_hint_w)
        right_w /= np.linalg.norm(right_w)
        up_w = np.cross(right_w, forward_w)
        up_w /= np.linalg.norm(up_w)

        right_g = R_w_g.T @ right_w
        up_g = R_w_g.T @ up_w

        pos_str = f"{lx:.4f} {ly:.4f} {lz:.4f}"
        xyaxes_str = f"{right_g[0]:.4f} {right_g[1]:.4f} {right_g[2]:.4f} {up_g[0]:.4f} {up_g[1]:.4f} {up_g[2]:.4f}"

        tree_c = ET.parse(CALIB_XML)
        root_c = tree_c.getroot()
        for cam in root_c.iter('camera'):
            if cam.attrib.get('name') == 'wrist_camera':
                cam.set('pos', pos_str)
                cam.set('xyaxes', xyaxes_str)
                cam.set('fovy', fovy_str)
        tree_c.write(CALIB_XML)

        model = mujoco.MjModel.from_xml_path(SCENE_XML)
        data = mujoco.MjData(model)
        renderer = mujoco.Renderer(model, height=480, width=640)
        reset_sim_state()

        renderer.update_scene(data, camera='wrist_camera')
        sim_rgb = renderer.render()
        sim_bgr = cv2.cvtColor(sim_rgb, cv2.COLOR_RGB2BGR)

        xml_snip = f'<camera name="wrist_camera" pos="{pos_str}" xyaxes="{xyaxes_str}" fovy="{fovy_str}" />'
        return jsonify({
            'real_img': img_to_base64(real_wrist_img),
            'sim_img': img_to_base64(sim_bgr),
            'xml_snippet': xml_snip
        })

@app.route('/save', methods=['POST'])
def save_settings():
    return jsonify({'msg': '✅ 성공: 현재 카메라 파라미터가 XML 파일에 영구 저장되었습니다!'})

if __name__ == '__main__':
    print("[*] Starting SO-101 Camera Calibrator Web GUI on http://0.0.0.0:7860...")
    app.run(host='0.0.0.0', port=7860, debug=False)
