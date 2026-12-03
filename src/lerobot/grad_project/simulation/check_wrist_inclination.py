"""Measure world camera inclination and isolate mount pitch from wrist flex.

Uses recorded states and frozen baseline geometry. Image comparisons do not
measure the unknown real-camera angle. All candidates are offline only.
"""
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from lerobot.grad_project.simulation.fit_wrist_multiview import Experiment
from lerobot.grad_project.simulation.diagnose_wrist_scale import BASE, ROOT, finite_json, read

OUT = ROOT / 'var/sim/wrist_inclination_check_20261115'


def main():
    OUT.mkdir(exist_ok=False)
    ex = Experiment()
    candidates = {}
    for angle in [-10, -5, 0, 5, 10]:
        x = np.zeros(12)
        x[8] = angle  # Camera-local right-axis rotation, about its optical centre.
        candidates[f'mount_{angle:+d}'] = x
    for angle in [-5, 5]:
        x = np.zeros(12)
        x[3] = angle
        candidates[f'wristflex_{angle:+d}'] = x
    profile = read(BASE / 'wrist_response.json')
    yy, xx = np.mgrid[:480, :640]
    xx, yy = (xx-320)/320, (yy-240)/240
    basis = np.stack([np.ones_like(xx), xx, yy, xx*xx, xx*yy, yy*yy], -1)
    gain = np.clip(np.exp(basis @ np.array(profile['gain_log_polynomial_RGB'])), *profile['gain_clip'])
    lut = np.array(profile['RGB_LUT'])
    rows, rigid_errors = [], []
    source_hashes = {str(BASE / f'ep{ep}/{name}'):hashlib.sha256((BASE / f'ep{ep}/{name}').read_bytes()).hexdigest() for ep in [353, 372] for name in ['scene.xml', 'config.json']}
    try:
        for item in ex.items:
            c = item['case']
            ep, frame = c['episode'], c['frame']
            prefix = f'ep{ep}_f{frame}'
            cv2.imwrite(str(OUT / f'{prefix}_real.jpg'), cv2.cvtColor(item['real']['wrist'], cv2.COLOR_RGB2BGR))
            for mode, x in candidates.items():
                rec = ex.measure(item, x, original=True, scale=2)
                e = ex.envs[ep]
                cid = e.id('camera', 'wrist')
                rotation = e.data.cam_xmat[cid].reshape(3, 3)
                forward = -rotation[:, 2]
                parent = int(e.model.cam_bodyid[cid])
                local = Rotation.from_quat(e.model.cam_quat[cid][[1, 2, 3, 0]]).as_matrix()
                rigid_errors.append(float(abs(rotation - e.data.xmat[parent].reshape(3, 3) @ local).max()))
                rec.update(mode=mode, angle_from_downward_vertical_deg=float(np.rad2deg(np.arccos(np.clip(-forward[2], -1, 1)))), optical_axis_world=forward.tolist(), camera_position_m=e.data.cam_xpos[cid].tolist(), camera_parent_body='gripper', fovy_deg=float(e.model.cam_fovy[cid]))
                rows.append(rec)
                im = e.image('wrist')
                im = np.clip(im * gain, 0, 255).astype('uint8')
                im = np.stack([lut[im[..., k], k] for k in range(3)], -1)
                im = np.clip(cv2.GaussianBlur(im.astype('float32'), (0, 0), profile['blur_sigma_px']), 0, 255).astype('uint8')
                cv2.imwrite(str(OUT / f'{prefix}_{mode}.jpg'), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
        summary = {}
        for mode in candidates:
            subset = [r for r in rows if r['mode'] == mode and r['stage'] == 'release']
            summary[mode] = {key:float(np.mean([r[key] for r in subset])) for key in ['angle_from_downward_vertical_deg', 'wrist_robot_boundary_px', 'wrist_red_boundary_px', 'red_size_error_pct', 'red_center_error_px', 'goal_error_px']}
            summary[mode]['max_floor_mm_all12'] = max(r['floor_mm'] for r in rows if r['mode'] == mode)
        protocol = {'angle':'0deg = optical axis straight down, image plane parallel to horizontal floor. 90deg = optical axis horizontal.', 'mount_pitch':'Camera-local X rotation only; camera world position, all joints/FOV/block sizes/poses fixed.', 'wristflex':'Recorded wrist_flex +/-5deg with camera mount fixed; changes camera world position AND orientation, as in a real rigid mount.', 'data':'12 historical recorded poses; no fit or selection used for deployment.', 'limits':'Real optical axis is not measured. A single visible goal edge cannot identify plane inclination uniquely; block silhouette also depends on block tilt and camera intrinsics. These counterfactuals test consistency, not a unique physical calibration.', 'defaults_changed':False}
        for name, value in [('results.json',rows), ('summary.json',summary), ('protocol.json',protocol)]:
            (OUT / name).write_text(json.dumps(finite_json(value), indent=2, allow_nan=False))
        for ep in [353, 372]:
            for c in [r for r in rows if r['episode'] == ep and r['mode'] == 'mount_+0']:
                for other in [r for r in rows if r['episode'] == ep and r['frame'] == c['frame'] and r['mode'].startswith('mount_')]:
                    np.testing.assert_allclose(other['camera_position_m'], c['camera_position_m'], atol=1e-12)
                    assert other['fovy_deg'] == c['fovy_deg']
        assert max(rigid_errors) < 1e-12
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == h for p, h in source_hashes.items())
        (OUT / 'verification.json').write_text(json.dumps({'rigid_mount_rotation_max_error':max(rigid_errors),'mount_pitch_camera_position_invariant':True,'FOV_invariant':True,'source_hashes':source_hashes},indent=2))
        html = '<meta charset="utf-8"><title>손목 카메라 기울기 검사</title><style>body{background:#15171b;color:white;font-family:sans-serif}.grid{display:grid;grid-template-columns:repeat(4,1fr);gap:8px}img{width:100%}header{position:sticky;top:0;background:#222;padding:10px;z-index:2}h2{scroll-margin-top:120px}pre{white-space:pre-wrap}a{color:cyan}</style><header><b>손목 카메라 기울기 검사</b><br>수직 아래를 보면 0°, 수평을 보면 90°. 표시 각도는 시뮬의 계산값이며 실제 카메라 측정값이 아닙니다.<br>실제 영상 겹침 <input id="alpha" type="range" min="0" max="1" step=".01" value="0"> <a href="#ep372_f384">질문한 장면</a></header>'
        for item in ex.items:
            c = item['case']
            prefix = f'ep{c["episode"]}_f{c["frame"]}'
            html += f'<h2 id="{prefix}">{prefix} {c["stage"]}</h2><div class="grid">'
            for mode in ['real', *candidates]:
                title = '실제' if mode == 'real' else ('현재' if mode == 'mount_+0' else mode)
                if mode != 'real':
                    rec = next(r for r in rows if r['episode'] == c['episode'] and r['frame'] == c['frame'] and r['mode'] == mode)
                    title += f' / 수직에서 {rec["angle_from_downward_vertical_deg"]:.1f}°'
                html += f'<div>{title}<div style="position:relative"><img src="{prefix}_{mode}.jpg">'
                if mode != 'real':
                    html += f'<img class="overlay" style="position:absolute;left:0;top:0;opacity:0" src="{prefix}_real.jpg">'
                html += '</div></div>'
            html += '</div>'
        html += '<script>alpha.oninput=()=>document.querySelectorAll(".overlay").forEach(x=>x.style.opacity=alpha.value)</script><pre>' + json.dumps(summary,indent=2) + '</pre>'
        (OUT / 'index.html').write_text(html)
        print(json.dumps(summary, indent=2), flush=True)
    finally:
        ex.close()


if __name__ == '__main__':
    main()
