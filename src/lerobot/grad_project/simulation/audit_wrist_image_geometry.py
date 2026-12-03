"""Audit original video/frame geometry before attempting further calibration."""
import json
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from lerobot.grad_project.simulation.diagnose_wrist_scale import BASE, ROOT

OUT = ROOT / 'var/sim/wrist_image_geometry_audit_20261115'
DATA = Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')


def main():
    OUT.mkdir(exist_ok=False)
    cases = json.loads((BASE / 'cases.json').read_text())
    metas = {r['episode_index']: r for r in pq.read_table(DATA / 'meta/episodes/chunk-000/file-000.parquet', filters=[('episode_index', 'in', [353, 372])]).to_pylist()}
    raw = pq.read_table(DATA / 'data/chunk-000/file-000.parquet', columns=['episode_index', 'frame_index', 'observation.state'], filters=[('episode_index', 'in', [353, 372])]).to_pylist()
    states = {(r['episode_index'], r['frame_index']): r['observation.state'] for r in raw}
    requests = {(c['episode'], c['frame']) for c in cases} | {(372, f) for f in [400, 420, 450, 480]}
    streams, rows = {}, []
    for ep, frame in sorted(requests):
        row = {'episode': ep, 'frame': frame, 'state': states[ep, frame]}
        prior = next((c for c in cases if c['episode'] == ep and c['frame'] == frame), None)
        if prior:
            row['stored_state_max_abs_difference'] = float(np.max(abs(np.array(prior['state']) - states[ep, frame])))
        for camera in ['top', 'wrist']:
            meta = metas[ep]
            key = 'videos/observation.images.' + camera
            path = DATA / key / f"chunk-{int(meta[key + '/chunk_index']):03d}" / f"file-{int(meta[key + '/file_index']):03d}.mp4"
            if str(path) not in streams:
                streams[str(path)] = json.loads(subprocess.check_output(['ffprobe', '-v', 'error', '-select_streams', 'v:0', '-show_entries', 'stream=width,height,sample_aspect_ratio,display_aspect_ratio,r_frame_rate,codec_name', '-of', 'json', str(path)]))
            ts = float(meta[key + '/from_timestamp']) + frame / 30
            buffer = subprocess.check_output(['ffmpeg', '-v', 'error', '-ss', str(ts), '-threads', '1', '-c:v', 'libdav1d', '-i', str(path), '-frames:v', '1', '-f', 'rawvideo', '-pix_fmt', 'rgb24', 'pipe:1'])
            im = np.frombuffer(buffer, np.uint8).reshape(480, 640, 3)
            cv2.imwrite(str(OUT / f'ep{ep}_f{frame}_real_{camera}.png'), cv2.cvtColor(im, cv2.COLOR_RGB2BGR))
            entry = {'source': str(path), 'timestamp_s': ts, 'shape': list(im.shape)}
            if prior:
                old = cv2.cvtColor(cv2.imread(str(BASE / f'ep{ep}_f{frame}_real_{camera}.png')), cv2.COLOR_BGR2RGB)
                entry['pixel_exact_equal_to_used_reference'] = bool(np.array_equal(old, im))
                entry['max_abs_difference_255'] = int(np.max(abs(old.astype(int) - im.astype(int))))
            row[camera] = entry
        rows.append(row)
        print(ep, frame, 'decoded', flush=True)
    (OUT / 'raw_verification.json').write_text(json.dumps({'streams': streams, 'frames': rows}, indent=2))
    thumbs = []
    for frame in [0, 148, 339, 384, 400, 420, 450, 480]:
        im = cv2.imread(str(OUT / f'ep372_f{frame}_real_wrist.png'))
        im = cv2.resize(im, (400, 300))
        cv2.putText(im, f'EP372 FRAME {frame}', (10, 25), 0, .6, (0, 255, 255), 2)
        thumbs.append(im)
    cv2.imwrite(str(OUT / 'real_sequence.jpg'), np.vstack([np.hstack(thumbs[:4]), np.hstack(thumbs[4:])]))


def measure():
    """Visible tape straightness and independent top-face/target ratios.

    Local line windows are manually specified and their sampled edges are saved
    for review. This is a limited k1 sensitivity check, not a lens calibration.
    """
    from scipy.optimize import minimize_scalar
    from lerobot.grad_project.simulation.diagnose_wrist_scale import red_mask

    ann = json.loads((ROOT / 'var/sim/wrist_pose_fov_20261112/annotations.json').read_text())
    seeds = []
    for ep, idx in [(353, 3), (372, 4)]:
        a, b, c = ann['target_pixels'][idx]
        seeds.extend([(ep, 0, 'near', a, b), (ep, 0, 'right', a, c)])
    seeds.extend([(353, 0, 'far', [350, 5], [520, 51]), (372, 0, 'far', [185, 12], [510, 91]), (372, 0, 'left', [121, 145], [158, 35]), (372, 420, 'right', [512, 242], [525, 88]), (372, 420, 'near', [350, 224], [497, 253])])
    edges = json.loads((ROOT / 'var/sim/wrist_pose_fov_20261112/multiview/summary.json').read_text())['release_visible_edge_metrics']
    seeds.extend((r['episode'], r['frame'], 'near', r['points'][0], r['points'][-1]) for r in edges if r['valid'])
    lines, overlays = [], {}

    def signed_line_error(points):
        centre = points.mean(0)
        _, _, vt = np.linalg.svd(points - centre, full_matrices=False)
        return (points - centre) @ vt[-1]

    for ep, frame, label, a, b in seeds:
        path = OUT / f'ep{ep}_f{frame}_real_wrist.png'
        im = cv2.imread(str(path))
        gray = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
        hsv = cv2.cvtColor(im, cv2.COLOR_BGR2HSV)
        canny = cv2.Canny(gray, 50, 120)
        a, b = np.array(a, float), np.array(b, float)
        direction = (b - a) / np.linalg.norm(b - a)
        normal = np.array([-direction[1], direction[0]])
        points = []
        for t in np.linspace(.04, .96, max(20, int(np.linalg.norm(b-a)/2))):
            centre = a + t*(b-a)
            choices = []
            for offset in range(-12, 13):
                uv = np.rint(centre + normal*offset).astype(int)
                x, y = uv
                if not (5 <= x < 635 and 5 <= y < 475) or not canny[y, x]:
                    continue
                patch = hsv[y-3:y+4, x-3:x+4]
                purple = (patch[..., 0] > 115) & (patch[..., 0] < 155) & (patch[..., 1] > 100) & (patch[..., 2] > 65)
                red = ((patch[..., 0] < 16) | (patch[..., 0] > 166)) & (patch[..., 1] > 70) & (patch[..., 2] > 45)
                if purple.mean() > .4 or red.mean() > .2:
                    continue
                if gray[y-3:y+4, x-3:x+4].max() - int(gray[y-3:y+4, x-3:x+4].min()) < 35:
                    continue
                choices.append((abs(offset), uv))
            if choices:
                points.append(min(choices, key=lambda v: v[0])[1])
        if len(points) < 20:
            continue
        points = np.unique(np.array(points, float), axis=0)
        errors = signed_line_error(points)
        row = {'episode':ep, 'frame':frame, 'edge':label, 'points':points.tolist(), 'span_px':float(np.linalg.norm(np.ptp(points, axis=0))), 'rms_straightness_px':float(np.sqrt(np.mean(errors**2))), 'p95_straightness_px':float(np.percentile(abs(errors),95)), 'max_straightness_px':float(abs(errors).max())}
        lines.append(row)
        key = ep, frame
        if key not in overlays:
            overlays[key] = im.copy()
        for xy in points:
            cv2.circle(overlays[key], tuple(xy.astype(int)), 1, (0,255,255), -1)
    # Fit one radial parameter with the current nominal focal; leave entire lines
    # out in a second set, instead of evaluating only the fitted straight edges.
    focal = 240 / np.tan(np.deg2rad(43.869586545580226)/2)
    K = np.array([[focal,0,320],[0,focal,240],[0,0,1.]],float)
    def correct(points, k):
        return cv2.undistortPoints(np.array(points,float).reshape(-1,1,2), K, np.array([k,0,0,0,0.]), P=K).reshape(-1,2)
    train = [r for r in lines if r['frame'] in [0,311,339]]
    check = [r for r in lines if r not in train]
    def loss(k, subset):
        return float(np.mean([np.mean(signed_line_error(correct(r['points'],k))**2) for r in subset]))
    opt = minimize_scalar(lambda k:loss(k,train), bounds=(-.6,.6), method='bounded')
    fit = {'model':'single k1 radial distortion, nominal focal fixed; no tangential/k2/sensor crop calibration', 'focal_px':float(focal), 'k1':float(opt.x), 'fit_line_count':len(train), 'check_line_count':len(check), 'fit_line_rms_before_px':float(np.sqrt(loss(0,train))), 'fit_line_rms_after_px':float(np.sqrt(loss(opt.x,train))), 'check_line_rms_before_px':float(np.sqrt(loss(0,check))), 'check_line_rms_after_px':float(np.sqrt(loss(opt.x,check))), 'block_effects':[]}
    for ep, frame in [(353,356),(372,384)]:
        im = cv2.cvtColor(cv2.imread(str(OUT/f'ep{ep}_f{frame}_real_wrist.png')),cv2.COLOR_BGR2RGB)
        y,x = np.where(red_mask(im));points=np.c_[x,y].astype(float)
        before=cv2.minAreaRect(points.astype('float32'))
        corrected=correct(points,opt.x);after=cv2.minAreaRect(corrected.astype('float32'))
        fit['block_effects'].append({'episode':ep,'frame':frame,'before_rect_px':list(before[1]),'after_rect_px':list(after[1]),'mean_size_change_pct':float((np.mean(np.sort(after[1])/np.sort(before[1]))-1)*100),'max_corner_shift_px':float(np.linalg.norm(corrected-points,axis=1).max())})
    for key, im in overlays.items():
        cv2.imwrite(str(OUT/f'ep{key[0]}_f{key[1]}_tape_edges.jpg'),im)

    # Manually marked TOP FACE, not the whole cuboid silhouette. The side face is
    # visibly below this quadrilateral. Image annotations have ~2px uncertainty.
    face=np.float32([[301,232],[334,239],[327,266],[294,259]])
    goal=np.float32([[231,223],[405,222],[414,301],[225,302]])
    H=cv2.getPerspectiveTransform(goal,np.float32([[0,0],[200,0],[200,100],[0,100]]))
    mapped=cv2.perspectiveTransform(face[None],H)[0]
    lengths=np.linalg.norm(np.roll(mapped,-1,axis=0)-mapped,axis=1)
    rng=np.random.default_rng(20261115);samples=[]
    for _ in range(1000):
        hp=cv2.getPerspectiveTransform((goal+rng.uniform(-2,2,goal.shape)).astype('float32'),np.float32([[0,0],[200,0],[200,100],[0,100]]))
        q=cv2.perspectiveTransform((face+rng.uniform(-2,2,face.shape)).astype('float32')[None],hp)[0]
        samples.append(np.linalg.norm(np.roll(q,-1,axis=0)-q,axis=1))
    face_report={'episode':372,'frame':420,'goal_inner_px':goal.tolist(),'red_top_face_px':face.tolist(),'projected_to_ground_plane_edge_lengths_mm':lengths.tolist(),'pixel_annotation_sensitivity_uniform_plusminus2px_interval_mm':np.percentile(samples,[2.5,97.5],axis=0).tolist(),'caveat':'Not a physical size measurement: assumes 20x10cm goal and projects elevated top face onto ground plane. 2cm height causes parallax. Intervals are pixel-annotation sensitivity, not statistical confidence or metrology.'}
    image=cv2.imread(str(OUT/'ep372_f420_real_top.png'))
    cv2.polylines(image,[goal.astype(int)],True,(0,255,255),2)
    cv2.polylines(image,[face.astype(int)],True,(0,255,0),2)
    cv2.imwrite(str(OUT/'top_face_vs_goal_annotation.jpg'),image)
    for name,value in [('tape_straightness.json',lines),('radial_check.json',fit),('top_face_check.json',face_report)]:
        (OUT/name).write_text(json.dumps(value,indent=2))
    print(json.dumps(fit,indent=2));print(json.dumps(face_report,indent=2))


def cross_view():
    """Fit fixed-size block XY/yaw to Top only, check wrist with recorded state."""
    from scipy.optimize import least_squares, linear_sum_assignment
    from lerobot.grad_project.simulation.environment import SO101Environment

    raw = json.loads((OUT/'raw_verification.json').read_text())
    state = next(r['state'] for r in raw['frames'] if r['episode']==372 and r['frame']==420)
    case = next(r for r in json.loads((BASE/'cases.json').read_text()) if r['episode']==372 and r['frame']==384)
    env = SO101Environment(BASE/'ep372/scene.xml', json.loads((BASE/'ep372/config.json').read_text()), render=False)
    env.reset(state, case['blocks'])
    face = np.array(json.loads((OUT/'top_face_check.json').read_text())['red_top_face_px'])
    wrist_face = np.array([[321,60],[394,88],[367,158],[290,130]], float)
    def project(p, camera):
        cid=env.id('camera',camera)
        v=(p-env.data.cam_xpos[cid])@env.data.cam_xmat[cid].reshape(3,3)
        f=240/np.tan(np.deg2rad(env.model.cam_fovy[cid])/2)
        return np.c_[320+f*v[:,0]/-v[:,2],240-f*v[:,1]/-v[:,2]]
    def corners(x):
        c,s=np.cos(x[2]),np.sin(x[2])
        xy=np.array([[-.02,-.02],[.02,-.02],[.02,.02],[-.02,.02]])@np.array([[c,s],[-s,c]])+x[:2]
        return np.c_[xy,np.full(4,.0201)]
    def residual(pred, ref):
        a,b=linear_sum_assignment(np.linalg.norm(pred[:,None]-ref[None],axis=2))
        return (pred[a]-ref[b]).ravel()
    start=case['blocks']['red']['position'][:2]
    fits=[least_squares(lambda x:residual(project(corners(x),'top'),face),[*start,yaw],max_nfev=150) for yaw in np.linspace(-np.pi,np.pi,8,endpoint=False)]
    fit=min(fits,key=lambda r:np.sum(r.fun**2))
    report={'episode':372,'frame':420,'fit':'block XY and yaw only, fixed 40x40x20mm, flat on floor; camera and joints unchanged','fitted_xy_m_yaw_rad':fit.x.tolist(),'manual_wrist_face_px':wrist_face.tolist(),'views':{}}
    for cam,ref in [('top',face),('wrist',wrist_face)]:
        pred=project(corners(fit.x),cam)
        err=residual(pred,ref).reshape(-1,2)
        report['views'][cam]={'predicted_top_face_px':pred.tolist(),'corner_rms_px':float(np.sqrt(np.mean(np.sum(err**2,axis=1)))),'center_distance_px':float(np.linalg.norm(pred.mean(0)-ref.mean(0))),'predicted_mean_edge_px':float(np.linalg.norm(np.roll(pred,-1,axis=0)-pred,axis=1).mean()),'annotated_mean_edge_px':float(np.linalg.norm(np.roll(ref,-1,axis=0)-ref,axis=1).mean())}
        im=cv2.imread(str(OUT/f'ep372_f420_real_{cam}.png'))
        cv2.polylines(im,[ref.astype(int)],True,(0,255,0),2)
        cv2.polylines(im,[np.rint(pred).astype(int)],True,(0,128,255),2)
        cv2.imwrite(str(OUT/f'cross_view_{cam}.jpg'),im)
    report['caveat']='Single manually annotated frame; pixel errors are not physical metrology. Does not isolate wrist extrinsics, joint conversion, Top calibration or block tilt as the unique cause.'
    (OUT/'cross_view.json').write_text(json.dumps(report,indent=2))
    env.close()
    print(json.dumps(report,indent=2))


def report():
    raw=json.loads((OUT/'raw_verification.json').read_text())
    checks=[r[c]['pixel_exact_equal_to_used_reference'] for r in raw['frames'] for c in ['top','wrist'] if 'pixel_exact_equal_to_used_reference' in r[c]]
    assert len(checks)==24 and all(checks)
    radial=json.loads((OUT/'radial_check.json').read_text())
    cross=json.loads((OUT/'cross_view.json').read_text())
    w=cross['views']['wrist']
    size=100*(w['predicted_mean_edge_px']/w['annotated_mean_edge_px']-1)
    def fig(name,caption):
        return f'<figure><img src="{name}" alt="{caption}"><figcaption>{caption}</figcaption></figure>'
    content=f'''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>손목 영상 원본·기하 검사</title>
<style>body{{font:17px/1.6 sans-serif;background:#121923;color:#e7eef7;margin:24px auto;max-width:1200px;padding:0 16px}}h1,h2{{line-height:1.3}}.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:16px}}figure{{margin:0}}img{{width:100%;height:auto}}figcaption{{padding:8px}}a{{color:#80c9ff}}.box{{background:#213044;padding:18px;border-radius:10px}}</style>
<h1>손목 영상 원본·기하 검사</h1><p>2026-11-15 · 에피소드 353·372 · 원본 관절값 사용 · 블록 4×4×2cm 고정 · 기본 시뮬 설정 변경 없음</p>
<div class="box"><b>원본 추출 오류는 발견하지 못했고, 장면에 따라 기하 일치 정도가 달랐습니다.</b><p>놓은 뒤 팔이 물러난 EP372 F420에서는 Top 영상만으로 복원한 블록 윗면이 손목 영상에서도 비슷하게 맞습니다. 이 한 장면이 전체 카메라·관절 보정의 정확성을 입증하지는 않습니다. 근접 놓기 장면의 큰 차이는 여전히 남아 있습니다.</p></div>
<h2>1. 원본 프레임 확인</h2><p>기존 비교 이미지 24/24장이 원본 영상에서 다시 추출한 프레임과 픽셀 단위로 동일했습니다. 12개 자세의 관절값도 동일합니다. 영상은 640×480, 정사각 픽셀, 30fps입니다. 비교 이미지 추출 단계의 잘림·늘림은 없었습니다. 촬영 당시 카메라 내부 처리까지 검증한 결과는 아닙니다.</p>
<h2>2. 렌즈 왜곡의 제한적 검사</h2><p>실제 테이프의 직선 17개를 검사했습니다. 9개로 단일 방사 왜곡 계수를 맞추고 나머지 8개를 확인했습니다. 확인 직선의 RMS는 {radial['check_line_rms_before_px']:.3f}→{radial['check_line_rms_after_px']:.3f}px로 거의 같습니다. 이 보정에 따른 두 근접 장면 블록 크기 변화는 약 0.4%였습니다. 큰 크기 차이를 설명하는 근거가 부족하여 적용하지 않았습니다. 정식 렌즈 캘리브레이션은 아닙니다.</p><div class="grid">{fig('ep372_f0_tape_edges.jpg','노란 점: 실제 영상에서 추출한 테이프 경계')}{fig('ep353_f311_tape_edges.jpg','블록·집게가 가리는 부분은 경계 검사에서 제외')}</div>
<h2>3. 블록 윗면을 두 카메라에서 비교</h2><p>EP372 F420: 실제 Top에서 표시한 윗면에 블록의 XY 위치와 수평 회전만 맞췄습니다. 손목 영상은 이 맞춤에 사용하지 않았습니다. 카메라·관절 변환은 고정했습니다. 초록은 수동 표시한 실제 윗면, 주황은 시뮬 기하를 투영한 윗면입니다.</p><p>Top 모서리 RMS {cross['views']['top']['corner_rms_px']:.1f}px, 손목 모서리 RMS {w['corner_rms_px']:.1f}px. 손목 윗면 평균 변 길이 차이 {size:+.1f}%. 수동 모서리 표시 오차와 한 장면이라는 한계가 있습니다.</p><div class="grid">{fig('cross_view_top.jpg','Top: 실제 윗면과 고정 크기 블록의 투영')}{fig('cross_view_wrist.jpg','손목: Top만으로 맞춘 블록을 독립적으로 확인')}</div>
<h2>4. 근접 장면의 문제는 남아 있음</h2><p>아래는 이전 검사에서 사용한 EP372 F384입니다. 전체 외곽에는 윗면뿐 아니라 옆면도 포함됩니다. 위의 F420 윗면 수치와 직접 같은 지표로 비교하면 안 됩니다. 단순한 전역 확대·화각 변경을 적용할 근거는 없습니다. 다음 분리 대상은 근접 자세의 관절 변환, 카메라 장착 변환, 실제 잡힌 블록의 높이·기울기입니다.</p><div class="grid">{fig('../wrist_scale/ep372_f384_real.jpg','근접 놓기: 실제')}{fig('../wrist_scale/ep372_f384_baseline.jpg','근접 놓기: 기존 시뮬')}</div>
<h2>실제 연속 장면</h2>{fig('real_sequence.jpg','같은 에피소드의 시작·파지·놓기·복귀·다음 파지')}
<p>자료: <a href="raw_verification.json">원본 대조</a> · <a href="radial_check.json">왜곡 검사</a> · <a href="cross_view.json">두 카메라 투영</a> · <a href="top_face_check.json">윗면/목표 구역 표시</a></p></html>'''
    (OUT/'index.html').write_text(content)
    link=ROOT/'var/sim/wrist_refine_color_guarded_20261112/image_geometry'
    if not link.exists():
        link.symlink_to('../'+OUT.name,target_is_directory=True)


if __name__ == '__main__':
    if '--report' in sys.argv:
        report()
    elif '--cross-view' in sys.argv:
        cross_view()
    elif '--measure' in sys.argv:
        measure()
    else:
        main()
