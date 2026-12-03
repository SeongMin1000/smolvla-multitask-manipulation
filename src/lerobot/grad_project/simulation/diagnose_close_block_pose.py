"""Separate fixed-size block-pose and joint-offset explanations of wrist images.

Offline image geometry only. Does not change defaults or command any robot.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
from pathlib import Path

import cv2
import numpy as np
from scipy.optimize import least_squares, linear_sum_assignment
from scipy.spatial.transform import Rotation

from lerobot.grad_project.simulation.diagnose_wrist_scale import BASE, ROOT
from lerobot.grad_project.simulation.environment import SO101Environment

RAW = ROOT / 'var/sim/wrist_image_geometry_audit_20261115'
OUT = ROOT / 'var/sim/close_block_pose_diagnosis_20261116'
# Visible 4x4cm broad face. Approximate manual corners, not metrology.
ANNOTATIONS = {
    (353, 356): [[332, 32], [584, 53], [518, 280], [311, 254]],
    (372, 384): [[345, 10], [604, 63], [514, 301], [294, 254]],
    (372, 420): [[321, 60], [394, 88], [367, 158], [290, 130]],
}
FACE = np.array([[-.02, .02, .01], [.02, .02, .01], [.02, -.02, .01], [-.02, -.02, .01]])
VERTICES = np.array(list(itertools.product([-.02, .02], [-.02, .02], [-.01, .01])))


def read(p):
    return json.loads(p.read_text())


def write(name, value):
    (OUT / name).write_text(json.dumps(value, indent=2, allow_nan=False))


def project(e, points, camera):
    cid = e.id('camera', camera)
    v = (np.asarray(points) - e.data.cam_xpos[cid]) @ e.data.cam_xmat[cid].reshape(3, 3)
    f = 240 / np.tan(np.deg2rad(e.model.cam_fovy[cid]) / 2)
    return np.c_[320 + f*v[:, 0]/-v[:, 2], 240 - f*v[:, 1]/-v[:, 2]]


def match(a, b):
    i, j = linear_sum_assignment(np.linalg.norm(a[:, None] - b[None], axis=2))
    return a[i] - b[j]


def make_case(ep, frame):
    cases = read(BASE/'cases.json')
    case = copy.deepcopy(next(c for c in cases if c['episode'] == ep and c['frame'] == (384 if frame == 420 else frame)))
    case['frame'] = frame
    if frame == 420:
        case['state'] = next(r['state'] for r in read(RAW/'raw_verification.json')['frames'] if r['episode'] == ep and r['frame'] == frame)
        fit = read(RAW/'cross_view.json')['fitted_xy_m_yaw_rad']
        case['blocks']['red'].update(position=[*fit[:2], .0101], yaw_rad=fit[2])
    else:
        r = next(r for r in read(ROOT/'var/sim/wrist_multiview_constrained_20261115/top_reconstruction.json') if r['episode'] == ep and r['frame'] == frame)
        case['blocks']['red'] = r['block']
    return case


def pose(case):
    b = case['blocks']['red']
    return np.array(b['position']), Rotation.from_euler('z', b['yaw_rad']).as_matrix()


def pnp_candidates(e, corners):
    cid = e.id('camera', 'wrist')
    f = 240 / np.tan(np.deg2rad(e.model.cam_fovy[cid])/2)
    K = np.array([[f, 0, 320], [0, f, 240], [0, 0, 1.]])
    camera_to_world = e.data.cam_xmat[cid].reshape(3, 3) @ np.diag([1., -1., -1.])
    # IPPE needs the explicitly zero-centred plane here. Supplying z=.01 to
    # this OpenCV build produced reversed reprojections; always verify pixels.
    plane = FACE - [0., 0., .01]
    ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(plane, np.asarray(corners, float), K, None, flags=cv2.SOLVEPNP_IPPE)
    if not ok:
        raise RuntimeError('Planar face pose failed')
    results = []
    for rv, tv in zip(rvecs, tvecs):
        rv, tv = cv2.solvePnPRefineLM(plane, np.asarray(corners, float), K, None, rv.copy(), tv.copy())
        rotation_cv = cv2.Rodrigues(rv)[0]
        rotation = camera_to_world @ rotation_cv
        position = e.data.cam_xpos[cid] + camera_to_world @ (tv.ravel() - rotation_cv @ np.array([0.,0.,.01]))
        vertices = VERTICES @ rotation.T + position
        uv = project(e, FACE @ rotation.T + position, 'wrist')
        cv_uv=cv2.projectPoints(plane,rv,tv,K,None)[0].reshape(-1,2)
        assert np.max(abs(uv-cv_uv)) < 1e-7
        results.append({'position_m': position.tolist(), 'rotation': rotation.tolist(),
                        'face_corner_rms_px': float(np.sqrt(np.mean(np.sum((uv-corners)**2, axis=1)))),
                        'bottom_height_mm': float(vertices[:, 2].min()*1000),
                        'top_height_mm': float(vertices[:, 2].max()*1000),
                        'broad_face_normal_tilt_deg': float(np.rad2deg(np.arccos(np.clip(rotation[2, 2], -1, 1))))})
    return sorted(results, key=lambda r:r['face_corner_rms_px'])


def floor(e):
    lowest = []
    for name in ['wrist_roll_follower_so101_v1', 'moving_jaw_so101_v1']:
        mesh = e.id('mesh', name)
        gid = next(g for g in range(e.model.ngeom) if e.model.geom_dataid[g] == mesh and e.model.geom_type[g] == 7)
        v = e.model.mesh_vert[e.model.mesh_vertadr[mesh]:e.model.mesh_vertadr[mesh]+e.model.mesh_vertnum[mesh]]
        w = v @ e.data.geom_xmat[gid].reshape(3, 3).T + e.data.geom_xpos[gid]
        lowest.append(w[:, 2].min())
    return max(0., -min(lowest)*1000)


def supported_fit(e, case, uv):
    """Fit height/tilt only as a cuboid touching the plane, never floating."""
    base, _ = pose(case)
    def unpack(x):
        r = Rotation.from_euler('xyz', [x[2],x[3],x[4]],degrees=True).as_matrix()
        p = np.r_[base[:2]+x[:2]/1000, abs(r[2])@np.array([.02,.02,.01])+.0001]
        return p,r
    def residual(x):
        p,r=unpack(x)
        return match(project(e,FACE@r.T+p,'wrist'),uv).ravel()
    starts=[[0,0,roll,pitch,np.rad2deg(case['blocks']['red']['yaw_rad'])] for roll,pitch in [(0,0),(30,0),(-30,0),(0,30),(0,-30)]]
    fits=[least_squares(residual,x,bounds=([-30,-30,-75,-75,-360],[30,30,75,75,360]),max_nfev=180,diff_step=.001) for x in starts]
    fit=min(fits,key=lambda r:np.sum(r.fun**2))
    p,r=unpack(fit.x)
    return {'position_m':p.tolist(),'rotation':r.tolist(),'face_corner_rms_px':float(np.sqrt(np.sum(fit.fun**2)/4)),
            'bottom_height_mm':float((VERTICES@r.T+p)[:,2].min()*1000),'broad_face_normal_tilt_deg':float(np.rad2deg(np.arccos(np.clip(r[2,2],-1,1)))),
            'optimizer_parameters':fit.x.tolist()}


def main():
    OUT.mkdir(exist_ok=False)
    cases = [make_case(*key) for key in ANNOTATIONS]
    hashes = {str(BASE/f'ep{ep}'/name):hashlib.sha256((BASE/f'ep{ep}'/name).read_bytes()).hexdigest() for ep in [353, 372] for name in ['scene.xml', 'config.json']}
    envs = {ep:SO101Environment(BASE/f'ep{ep}/scene.xml', read(BASE/f'ep{ep}/config.json'), render=False) for ep in [353, 372]}
    goal = np.array(read(ROOT/'var/sim/wrist_pose_fov_20261112/annotations.json')['target_world'])
    # Use fresh raw-image edge extraction, avoiding red/finger occlusions.
    edges = read(RAW/'tape_straightness.json')
    rng = np.random.default_rng(20261116)
    rows = []
    for c in cases:
        e = envs[c['episode']]
        e.reset(c['state'], c['blocks'])
        uv = np.array(ANNOTATIONS[c['episode'], c['frame']], float)
        candidates = pnp_candidates(e, uv)
        samples = [pnp_candidates(e, uv+rng.uniform(-2, 2, uv.shape))[0] for _ in range(100)]
        row = {'episode':c['episode'], 'frame':c['frame'], 'state':c['state'], 'annotated_face_px':uv.tolist(), 'case':c, 'candidates':candidates,
               'annotation_sensitivity_bottom_height_mm':np.percentile([r['bottom_height_mm'] for r in samples], [2.5, 97.5]).tolist(),
               'supported_fit':supported_fit(e,c,uv)}
        rows.append(row)
        print('BLOCK', c['episode'], c['frame'], [(round(r['face_corner_rms_px'],2),round(r['bottom_height_mm'],2),round(r['broad_face_normal_tilt_deg'],2)) for r in candidates], flush=True)
    write('block_pose.json', rows)

    def metrics(c, delta):
        e = envs[c['episode']]
        state = np.array(c['state']); state[:5] += delta
        e.reset(state, c['blocks'])
        p, r = pose(c)
        pred = project(e, FACE@r.T+p, 'wrist')
        error = match(pred, np.array(ANNOTATIONS[c['episode'], c['frame']]))
        lines = [a for a in edges if a['episode']==c['episode'] and a['frame']==c['frame'] and a['edge']=='near']
        points = np.array(lines[0]['points']) if lines else None
        g = project(e, goal, 'wrist')
        v = g[1]-g[0]
        ge = (v[0]*(points[:,1]-g[0,1])-v[1]*(points[:,0]-g[0,0]))/np.linalg.norm(v) if points is not None else np.array([0.])
        return error, ge, floor(e)

    # Two near frames fit, withdrawn-arm frame checks pose transfer. No block
    # position, camera mount/FOV or jaw mapping changes in joint-only conditions.
    fits = []
    for guarded in [False, True]:
        def residual(delta):
            result = []
            for c in cases[:2]:
                err, ge, penetration = metrics(c, delta)
                result.extend(err.ravel()/5)
                if guarded:
                    result.extend(ge/2/np.sqrt(len(ge)))
                    result.append(max(penetration-.8, 0)*5)
            result.extend(delta*.1)
            return np.array(result)
        fit = least_squares(residual, np.zeros(5), bounds=(-8, 8), max_nfev=180, diff_step=.001)
        entries=[]
        for c in cases:
            err, ge, penetration = metrics(c, fit.x)
            before, bg, bp = metrics(c, np.zeros(5))
            entries.append({'episode':c['episode'],'frame':c['frame'],'split':'check' if c['frame']==420 else 'fit',
                            'face_corner_rms_before_px':float(np.sqrt(np.mean(np.sum(before**2,axis=1)))),
                            'face_corner_rms_after_px':float(np.sqrt(np.mean(np.sum(err**2,axis=1)))),
                            'goal_line_mean_abs_before_px':float(abs(bg).mean()),'goal_line_mean_abs_after_px':float(abs(ge).mean()),
                            'cad_floor_before_mm':bp,'cad_floor_after_mm':penetration})
        fits.append({'mode':'guarded_joints' if guarded else 'face_only_joints', 'delta_deg':fit.x.tolist(), 'nfev':fit.nfev, 'optimizer_success':bool(fit.success),'rows':entries})
        print('JOINT', json.dumps(fits[-1]),flush=True)
    write('joint_fits.json',fits)
    write('protocol.json',{'dimensions_m':[.04,.04,.02], 'block_pose_fit':'Wrist four manually annotated broad-face corners, fixed intrinsics and robot mapping. Both IPPE solutions retained. Top and floor height are checks.',
                          'joint_fit':'Shared5offsets on353356+372384; blockposes from previousTop-only reconstruction, cameras frozen;420checks transfer. Guarded condition also uses visible goal line and CADfloor penalty.',
                          'limits':'Only two near frames and one withdrawn frame. Manual corners ~2px. PnP assumes observed broad face is the 4x4cm face. No inferred pose constitutes physical measurement. Floating block fit is not deployable. Historical calibration already used these episodes.',
                          'default_changed':False,'rollout_test':False})
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in hashes.items())
    write('source_hashes.json',hashes)
    for e in envs.values():e.close()


def add_supported():
    rows=read(OUT/'block_pose.json')
    for row in rows:
        c=row['case'];ep=c['episode']
        e=SO101Environment(BASE/f'ep{ep}/scene.xml',read(BASE/f'ep{ep}/config.json'),render=False)
        e.reset(c['state'],c['blocks'])
        row['supported_fit']=supported_fit(e,c,np.array(row['annotated_face_px']))
        print('SUPPORTED',ep,c['frame'],row['supported_fit'],flush=True)
        e.close()
    write('block_pose.json',rows)


def render_report():
    import mujoco
    from lerobot.grad_project.simulation.diagnose_wrist_scale import boundary_distance, red_mask, mask_rect
    rows=read(OUT/'block_pose.json'); jointfits=read(OUT/'joint_fits.json')
    profile=read(BASE/'wrist_response.json')
    yy,xx=np.mgrid[:480,:640];xx,yy=(xx-320)/320,(yy-240)/240
    basis=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1)
    gain=np.clip(np.exp(basis@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);lut=np.array(profile['RGB_LUT'])
    labels={'baseline':'既存 / Top 기준 평면 배치','free_block':'블록 높이·기울기 자유 (비물리적 후보 포함)','supported_block':'블록 바닥 접촉 유지 + 기울기','face_only_joints':'관절만 변경 / 블록 화면 기준','guarded_joints':'관절만 변경 / 목표선·바닥 제약 포함'}
    labels['baseline']='기존 / Top 기준 평면 배치'
    metrics=[]
    for row in rows:
        c=row['case'];ep,frame=c['episode'],c['frame'];prefix=f'ep{ep}_f{frame}'
        e=SO101Environment(BASE/f'ep{ep}/scene.xml',read(BASE/f'ep{ep}/config.json'),render=False)
        e.model.vis.quality.offsamples=0;e.renderer=mujoco.Renderer(e.model,480,640)
        seg=mujoco.Renderer(e.model,480,640);seg.enable_segmentation_rendering()
        original_fov=e.model.cam_fovy.copy();original_cam_pos=e.model.cam_pos.copy();original_size=e.model.geom_size.copy()
        real={cam:cv2.cvtColor(cv2.imread(str(RAW/f'{prefix}_real_{cam}.png')),cv2.COLOR_BGR2RGB) for cam in ['top','wrist']}
        for cam in real:
            cv2.imwrite(str(OUT/f'{prefix}_{cam}_real.jpg'),cv2.cvtColor(real[cam],cv2.COLOR_RGB2BGR))
        ann=real['wrist'].copy();cv2.polylines(ann,[np.array(row['annotated_face_px'],int)],True,(0,255,0),2)
        cv2.imwrite(str(OUT/f'{prefix}_annotated.jpg'),cv2.cvtColor(ann,cv2.COLOR_RGB2BGR))
        for mode in labels:
            state=np.array(c['state'])
            if 'joints' in mode:
                fit=next(f for f in jointfits if f['mode']==mode);state[:5]+=fit['delta_deg']
            e.reset(state,c['blocks'])
            if mode in ['free_block','supported_block']:
                candidate=row['candidates'][0] if mode=='free_block' else row['supported_fit']
                first=e.block_joints['red'];r=np.array(candidate['rotation']);p=np.array(candidate['position_m'])
                e.data.qpos[first:first+3]=p;e.data.qpos[first+3:first+7]=Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
                mujoco.mj_forward(e.model,e.data)
            else:
                p,r=pose(c)
            result={'episode':ep,'frame':frame,'mode':mode,'block_bottom_mm':float((VERTICES@r.T+p)[:,2].min()*1000)}
            for cam in ['top','wrist']:
                seg.update_scene(e.data,camera=cam);s=seg.render()
                b=(s[...,0]==e.id('geom','block_red_geom'))&(s[...,1]==mujoco.mjtObj.mjOBJ_GEOM)
                if cam=='top':
                    h=cv2.cvtColor(real[cam],cv2.COLOR_RGB2HSV)
                    a=((h[...,0]<16)|(h[...,0]>166))&(h[...,1]>45)&(h[...,2]>20)
                    roi=np.zeros_like(a);roi[190:310,250:370]=True;a&=roi
                else:
                    a=red_mask(real[cam])
                result[cam+'_red_boundary_px']=float(boundary_distance(a,b))
                result[cam+'_red_iou']=float((a&b).sum()/max(1,(a|b).sum()))
                if cam=='wrist':
                    ra,rb=mask_rect(a),mask_rect(b)
                    result['wrist_visible_size_error_pct']=float(np.mean(abs(rb[2:]/ra[2:]-1))*100)
                im=e.image(cam)
                if cam=='wrist':
                    im=np.clip(im*gain,0,255).astype('uint8');im=np.stack([lut[im[...,k],k] for k in range(3)],-1)
                    im=np.clip(cv2.GaussianBlur(im.astype('float32'),(0,0),profile['blur_sigma_px']),0,255).astype('uint8')
                cv2.imwrite(str(OUT/f'{prefix}_{cam}_{mode}.jpg'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
            metrics.append(result)
            assert np.array_equal(e.model.cam_fovy,original_fov) and np.array_equal(e.model.cam_pos,original_cam_pos)
            assert np.array_equal(e.model.geom_size,original_size)
            print('RENDER',ep,frame,mode,round(result['top_red_iou'],3),round(result['wrist_red_iou'],3),flush=True)
        seg.close();e.close()
    write('render_metrics.json',metrics)
    html='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>근접 블록 자세·관절 분리 검사</title>
<style>body{background:#151c27;color:#edf1f7;font:16px/1.6 sans-serif;margin:20px}header{position:sticky;top:0;background:#243145;padding:14px;z-index:2}.grid{display:grid;grid-template-columns:repeat(3,minmax(220px,1fr));gap:12px}.image{position:relative}img{width:100%;display:block}.overlay{position:absolute;left:0;top:0;opacity:0}table{border-collapse:collapse}td,th{padding:8px;border:1px solid #567}a{color:#80c9ff}h2{scroll-margin-top:160px}@media(max-width:800px){.grid{grid-template-columns:1fr}}</style>
<header><b>근접 놓기: 블록 자세 vs 관절 변환</b><br>실제 영상 겹침 <input id="alpha" type="range" min="0" max="1" step=".01" value="0"> <span id="percent">0%</span><br>블록4×4×2cm 고정 · 카메라 고정 · 기본 설정 미적용 · 모델 성능 실험 아님</header>
<p>목표: 손목 화면에서 블록이 작아 보이는 현상을 블록 높이·기울기 또는 관절 오프셋으로 설명할 수 있는지 분리 검사했습니다. 실제 영상 3장, 수동 윗면 모서리 약2px 불확실성. 두 근접 자세를 관절 보정에 사용하고 물러난 자세를 확인했습니다.</p>
<p><b>블록을 자유롭게 맞추면 근접 화면은 맞지만 바닥에서15~17mm 떠 있어야 합니다. 바닥 접촉을 유지하면 잔여 오차가 남습니다. 공통 관절 보정은 근접 화면을 개선하지만 물러난 자세를 악화시킵니다. 어느 후보도 기본 보정으로 채택하지 않았습니다.</b></p>
<p>주황/초록 모서리 대신 아래는 실제 형상 렌더링 비교입니다. 자유 블록 후보는 기하 가설일 뿐이며, 물리 시뮬레이션으로 안정된 자세가 아닙니다. 바닥에 한 모서리만 닿은 기울어진 후보 역시 정적 안정성을 검증하지 않았습니다.</p>'''
    html+='<table><tr><th>장면</th><th>자유 블록의 바닥 높이</th><th>바닥 접촉 후보 기울기</th><th>관절 보정 전→후 윗면 모서리 RMS</th></tr>'
    for row in rows:
        c=row['case'];j=next(r for r in jointfits[1]['rows'] if r['episode']==c['episode'] and r['frame']==c['frame'])
        html+=f'<tr><td>{c["episode"]}/{c["frame"]}</td><td>{row["candidates"][0]["bottom_height_mm"]:+.1f}mm</td><td>{row["supported_fit"]["broad_face_normal_tilt_deg"]:.1f}°</td><td>{j["face_corner_rms_before_px"]:.1f}→{j["face_corner_rms_after_px"]:.1f}px</td></tr>'
    html+='</table><p>자유 블록의 음수 높이는 바닥 침범입니다. 특히 멀어진 화면에서는2px 모서리 오차도 깊이 추정을 크게 바꾸므로, 이 수치를 실제 높이 측정값으로 해석하면 안 됩니다.</p>'
    for row in rows:
        ep,frame=row['episode'],row['frame'];prefix=f'ep{ep}_f{frame}'
        html+=f'<h2 id="{prefix}">에피소드{ep} / 프레임{frame} — {"물러난 자세 / 관절 보정 확인" if frame==420 else "근접 놓기 / 관절 보정 사용"}</h2>'
        for cam in ['wrist','top']:
            html+=f'<h3>{cam}</h3><div class="grid">'
            for mode,label in [('real','실제')]+list(labels.items()):
                html+=f'<div>{label}<div class="image"><img loading="lazy" src="{prefix}_{cam}_{mode}.jpg">'
                if mode!='real':
                    html+=f'<img class="overlay" loading="lazy" src="{prefix}_{cam}_real.jpg">'
                html+='</div></div>'
            html+='</div>'
        html+=f'<details><summary>수동 윗면 모서리 표시</summary><img style="max-width:640px" src="{prefix}_annotated.jpg"></details>'
    html+='<p><a href="block_pose.json">블록 자세 및 ±2px 민감도</a> · <a href="joint_fits.json">관절 결과</a> · <a href="render_metrics.json">동일 렌더 지표</a> · <a href="protocol.json">조건·한계</a></p><script>alpha.oninput=()=>{document.querySelectorAll(".overlay").forEach(x=>x.style.opacity=alpha.value);percent.textContent=Math.round(alpha.value*100)+"%"}</script></html>'
    (OUT/'index.html').write_text(html)
    link=ROOT/'var/sim/wrist_refine_color_guarded_20261112/close_block_pose'
    if not link.exists():link.symlink_to('../'+OUT.name,target_is_directory=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in read(OUT/'source_hashes.json').items())


if __name__ == '__main__':
    import sys
    if '--render' in sys.argv:
        render_report()
    elif '--supported' in sys.argv:
        add_supported()
    else:
        main()
