"""SO-101-native spawn grid; preserves the approved scene and motion recipe.

Grid row direction is world X (away from robot); columns are world Y. The
mirror axis passes through the painted target, not the slightly offset base.
Reachability is sampled static IK/contact screening, NOT rollout success.
"""

import argparse
from collections import Counter
import itertools
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation

from lerobot.grad_project.simulation.calibration import COLORS
from lerobot.grad_project.simulation.so101_pose_flow import PoseFlow, pose_recipe


def lattice(table, block_width, gap=.005):
    """Tile a rectangular hole exactly, with 1.5--2 block-width cells."""
    outer = np.array([table['target_width_m'], table['target_length_m']]) + 2*table['border_m']
    choices = []
    for clearance in np.linspace(.005, .010, 101):
        hole = outer + 2*clearance
        ranges = [range(int(np.ceil(w/(2*block_width)-1e-9)),
                        int(np.floor(w/(1.5*block_width)+1e-9))+1) for w in hole]
        for counts in itertools.product(*ranges):
            dims = hole/np.array(counts)
            choices.append((abs(clearance-gap), -np.prod(dims), clearance, counts, dims))
    if not choices:
        raise ValueError('Cannot tile the target with the requested cell sizes and gap')
    _, _, gap, counts, dims = min(choices, key=lambda x: x[:2])
    center = np.array(table['target_center_m'][:2])
    bounds = np.array(table['paper']['bounds_m']).reshape(2, 2)
    result = []
    limits = np.ceil(2*np.max(abs(bounds-center[:,None]),axis=1)/dims).astype(int)+1
    for i in range(-limits[0], limits[0]+1):
        for j in range(-limits[1], limits[1]+1):
            if i % 2 != (counts[0]-1) % 2 or j % 2 != (counts[1]-1) % 2:
                continue
            if abs(i) < counts[0] and abs(j) < counts[1]:
                continue
            xy = center + np.array([i,j])*dims/2
            if np.any(xy-dims/2 < bounds[:,0]) or np.any(xy+dims/2 > bounds[:,1]):
                continue
            result.append(dict(row=i, column=j, center_m=xy.tolist(), size_m=dims.tolist()))
    return result, float(gap)


def project(env, points):
    cid = env.id('camera', 'top')
    local = (np.asarray(points)-env.data.cam_xpos[cid])@env.data.cam_xmat[cid].reshape(3,3)
    depth = -local[:,2]
    t = np.tan(np.deg2rad(env.model.cam_fovy[cid])/2)
    normalized = local[:,:2]/depth[:,None]/[t*640/480,t]
    pixels = (normalized*[1,-1]+1)*[320,240]
    return pixels, depth, normalized


def visible(env, zone, height):
    xy, half = np.array(zone['center_m']), np.array(zone['size_m'])/2
    points = [[*(xy+half*[i,j]), z] for i,j,z in itertools.product([-1,1],[-1,1],[0,height])]
    _, depth, norm = project(env, points)
    return bool(np.all(depth>.01) and np.all(abs(norm)<.96))


def approach_rotation(xy, yaw_deg, pitch_deg, root_to_block=None):
    """Pitch in the arm's radial plane, accounting for off-axis grasp point.

    After a wrist quarter-turn the TCP's lateral offset changes. Using the
    block azimuth directly overconstrains a five-DOF arm's pitched orientation.
    Solve the radial azimuth at the gripper body origin instead.
    """
    azimuth = np.arctan2(xy[1],xy[0])
    for _ in range(12 if root_to_block is not None else 1):
        rotation = (Rotation.from_euler('z',azimuth).as_matrix()
                    @ Rotation.from_euler('y',pitch_deg,degrees=True).as_matrix()
                    @ Rotation.from_euler('z',np.deg2rad(yaw_deg)-azimuth).as_matrix())
        if root_to_block is not None:
            root = np.asarray(xy)-(rotation@root_to_block)[:2]
            azimuth = np.arctan2(root[1],root[0])
    return rotation


def screen(pilot, zone, offset=.004, yaw_limit=15., pitch_deg=0., centre_only=False):
    """Nine micro positions, three yaws, descent/short-lift/hover heights.

    Checks native joint limits, <=2.5mm TCP error, <=3.44deg orientation error,
    >=0.5deg joint margin and robot/table/self penetrations on private MjData.
    No spawned blocks enter this static filter; actual grasp remains to test.
    """
    e, d = pilot.env, pilot.ikdata
    d.qpos[:] = e.data.qpos
    for address in e.block_joints.values():
        d.qpos[address:address+3] = [1,1,1]
    d.qpos[e.qpos_ids[5]] = pilot.flow['approach_open_rad']
    robot = set()
    for g in range(e.model.ngeom):
        b = int(e.model.geom_bodyid[g])
        while b:
            if b == e.id('body','base'):
                robot.add(g)
                break
            b = int(e.model.body_parentid[b])
    worst = dict(position_error_m=0., rotation_error_deg=0., min_joint_margin_deg=180.)
    samples = [(0.,0.,0.)] if centre_only else itertools.product([-offset,0,offset],[-offset,0,offset],[-yaw_limit,0,yaw_limit])
    for dx,dy,yaw in samples:
        rot = approach_rotation(np.array(zone['center_m'])+[dx,dy],
                                yaw+pilot.flow.get('grasp_roll_offset_deg',0.),pitch_deg,
                                (pilot.local+[pilot.flow['approach_fixed_finger_clearance_m'],0,0]
                                 if pilot.flow.get('grasp_roll_offset_deg',0.) else None))
        xy = np.array(zone['center_m'])+[dx,dy]-(rot@np.array([.005,0,0]))[:2]
        for height in [.011,.026,pilot.flow['block_hover_height_m']]:
            target = np.r_[xy,height]
            try:
                q = pilot.solve_pose(target,rot)
            except RuntimeError:
                return False, 'ik', worst
            p,r = pilot.pose(d)
            margin = float(np.rad2deg(np.minimum(q-pilot.bounds[:,0],pilot.bounds[:,1]-q)).min())
            worst['position_error_m'] = max(worst['position_error_m'],float(np.linalg.norm(p-target)))
            worst['rotation_error_deg'] = max(worst['rotation_error_deg'],float(np.rad2deg(Rotation.from_matrix(rot.T@r).magnitude())))
            worst['min_joint_margin_deg'] = min(worst['min_joint_margin_deg'],margin)
            if margin < .5:
                return False, 'joint_margin', worst
            for c in d.contact:
                g1,g2 = int(c.geom1),int(c.geom2)
                if c.dist < -.0002 and (g1 in robot or g2 in robot):
                    return False, 'robot_collision', worst
    return True, 'ok', worst


def adaptive_screen(pilot, zone):
    """Prefer upright; keep one pitch that passes all microspawns/heights."""
    attempts=[]
    for pitch in [0.,-10.,-20.,-30.,-40.,-50.,10.,20.,30.]:
        ok,reason,metrics=screen(pilot,zone,pitch_deg=pitch,centre_only=True)
        if ok:
            ok,reason,metrics=screen(pilot,zone,pitch_deg=pitch)
        attempts.append(dict(pitch_deg=pitch,reason=reason))
        if ok:
            zone['approach_pitch_deg']=pitch
            zone['pitch_search']=attempts
            return ok,reason,metrics
    zone['pitch_search']=attempts
    return False,reason,metrics


def sample_layout(report, seed):
    """Bounded random micro-offset/yaw, >=75mm centre distance, distinct zones."""
    rng = np.random.default_rng(seed)
    zones = report['zones']
    half_block = np.array(report['block_size_m'][:2])/2
    for _ in range(1000):
        selected = rng.choice(len(zones),5,replace=False)
        result = {}
        for color,index in zip(COLORS,selected,strict=True):
            zone = zones[index]
            xy = np.array(zone['center_m'])+rng.uniform(-.004,.004,2)
            yaw = rng.uniform(-15,15)*np.pi/180
            extent = abs(Rotation.from_euler('z',yaw).as_matrix()[:2,:2])@half_block
            if np.any(abs(xy-zone['center_m'])+extent > np.array(zone['size_m'])/2-.001):
                break
            result[color] = dict(zone_id=zone['id'], position=[*xy,report['block_size_m'][2]/2+.0001],yaw_rad=float(yaw))
        if len(result)!=5:
            continue
        points = np.array([r['position'][:2] for r in result.values()])
        dist = np.linalg.norm(points[:,None]-points[None,:],axis=-1)
        np.fill_diagonal(dist,np.inf)
        if dist.min() >= report['min_center_distance_m']:
            return result
    raise RuntimeError('Cannot find a five-block layout under spacing constraints')


def overlay_image(env, rgb, report, show_rejected=False):
    """Projected floor debug overlay only; never changes physics or raw images."""
    import cv2
    out = rgb.copy()
    zones = report['zones']+(report['rejected'] if show_rejected else [])
    for zone in zones:
        xy,half = np.array(zone['center_m']),np.array(zone['size_m'])/2
        corners = np.array([[*(xy+half*[i,j]),.001] for i,j in [(-1,-1),(-1,1),(1,1),(1,-1)]])
        pixel,depth,_ = project(env,corners)
        if np.any(depth<=0):
            continue
        active = 'id' in zone
        cv2.polylines(out,[np.round(pixel).astype(np.int32)],True,(20,170,240) if active else (180,120,120),1,cv2.LINE_AA)
        center,_,_ = project(env,[[*xy,.001]])
        label = zone.get('id','x')
        pos = tuple(np.round(center[0]-[10,-3]).astype(int))
        cv2.putText(out,label,pos,cv2.FONT_HERSHEY_SIMPLEX,.35,(0,40,70) if active else (150,50,50),1,cv2.LINE_AA)
    center,_,_ = project(env,[[*report['target_center_m'],.001]])
    cv2.putText(out,'Target Area',tuple(np.round(center[0]-[35,0]).astype(int)),0,.4,(0,80,180),1,cv2.LINE_AA)
    return out


def make_preview(pilot, report, output):
    from PIL import Image
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle
    e = pilot.env
    sample = sample_layout(report,0)
    pose = pilot.mapping['observe']
    e.reset(state=e.units.from_sim(np.r_[pose['native_rad'],pose['gripper_rad']]),blocks=sample)
    raw = e.image('top')
    Image.fromarray(raw).save(output/'top.png')
    Image.fromarray(overlay_image(e,raw,report)).save(output/'top_zones.png')
    Image.fromarray(overlay_image(e,raw,report,True)).save(output/'top_rejected.png')
    fig,ax = plt.subplots(figsize=(10,7))
    for zone in report['zones']+report['rejected']:
        x,y = zone['center_m'];dx,dy = zone['size_m'];active='id' in zone
        ax.add_patch(Rectangle(((y-dy/2)*100,(x-dx/2)*100),dy*100,dx*100,
                               facecolor='#d8effa' if active else '#f5e5e5',edgecolor='#2288bb' if active else '#ddbbbb'))
        if active:
            ax.text(y*100,x*100,zone['id'],ha='center',va='center',fontsize=9)
    x,y = report['target_center_m'];dx,dy = report['target_outer_size_m']
    ax.add_patch(Rectangle(((y-dy/2)*100,(x-dx/2)*100),dy*100,dx*100,facecolor='#333333'))
    dx,dy = report['target_inner_size_m']
    ax.add_patch(Rectangle(((y-dy/2)*100,(x-dx/2)*100),dy*100,dx*100,facecolor='white'))
    ax.text(y*100,x*100,'Target Area',ha='center',va='center')
    ax.axvline(y*100,color='#888888',linestyle='--',linewidth=.6)
    ax.set(xlim=(-33,33),ylim=(48,-3),xlabel='World Y (cm): image left / right',ylabel='World X (cm): away from robot',
           title=f"SO-101: {len(report['zones'])} usable zones | blue=IK screened; pink=excluded")
    ax.set_aspect('equal');fig.tight_layout();fig.savefig(output/'plan.png',dpi=140);plt.close(fig)
    (output/'example_layout.json').write_text(json.dumps(sample,indent=2)+'\n')
    rows = ''.join(f"<tr><td>{r['x_m']*100:.2f}</td><td>{r['left']}</td><td>{r['center']}</td><td>{r['right']}</td><td>{' '.join(r['ids'])}</td></tr>" for r in report['rows'])
    html = '''<!doctype html><meta charset="utf-8"><title>SO-101 구역 배치</title>
<style>body{font:16px system-ui;background:#142032;color:#eef5ff;max-width:1100px;margin:25px auto;padding:15px}img{width:100%}button{padding:10px;margin:5px}td,th{border:1px solid #667;padding:9px}table{border-collapse:collapse}a{color:#8cf}</style>
<h1>SO-101 출발 구역: COUNT개</h1><p>목표 검은 선에서 GAPmm 이격 · 구역 SIZEcm · 블록 4×4×2cm · 좌우 대칭.</p>
<p>APPROACH의 IK·관절 한계·접촉 검사 기준입니다. <b>모든 구역의 실제 파지·운반 성공을 검증한 결과는 아닙니다.</b> 제외 구역과 사유는 JSON에 있습니다. 카메라 시야 검사는 로봇의 일시적인 가림을 보장하지 않습니다.</p>
<button onclick="document.getElementById('top').src='top_zones.png'">구역 켜기</button><button onclick="document.getElementById('top').src='top.png'">구역 끄기</button><button onclick="document.getElementById('top').src='top_rejected.png'">제외 구역도 보기</button>
<img id="top" src="top_zones.png"><h2>위에서 본 구역 도면</h2><img src="plan.png">
<p>예시 배치는 5개 블록 중심 간 최소 7.5cm. 미세 위치 ±4mm, 회전 ±15°. 대본/수집은 아직 시작하지 않았습니다. 오버레이는 디버그 표시이며 학습 영상에는 넣지 않습니다.</p>
<table><tr><th>행 위치: 로봇에서 X(cm)</th><th>왼쪽</th><th>중앙</th><th>오른쪽</th><th>구역 ID</th></tr>ROWS</table>
<p><a href="report.json">구역·제외 사유·검사 결과 JSON</a> · <a href="example_config.json">예시 장면 설정</a> · <a href="../motion.html">승인한 이동 영상</a></p>'''
    html = html.replace('COUNT',str(len(report['zones']))).replace('GAP',f"{report['target_gap_m']*1000:.1f}").replace('SIZE',' × '.join(f'{v*100:.2f}' for v in report['zones'][0]['size_m'])).replace('ROWS',rows)
    html=html.replace('APPROACH','외부 카메라 및 '+('위치별 기울어진 집기·65mm 호버' if report.get('approach_mode')=='adaptive' else '수직 집기·65mm 호버'))
    if report.get('approach_mode')=='adaptive':
        html += '<p>이번 변경은 출발 구역의 접근 자세 탐색입니다. 중앙 Stack Hover/수직 하강은 변경하지 않았습니다. 기울어진 집기 실행과 운반 연결은 추가 검증이 필요합니다.</p>'
    (output/'index.html').write_text(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--approach-mode',choices=['upright','adaptive'],default='upright')
    parser.add_argument('--grasp-roll-offset-deg',type=float,default=0.,
                        help='0 reproduces historical grid; -90 screens the new collector roll (not yet a validated collection grid)')
    args = parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cfg = pose_recipe(0,args.grasp_roll_offset_deg)
    pilot = PoseFlow(cfg,args.output,True)
    e = pilot.env
    try:
        block = 2*e.model.geom_size[e.id('geom','block_red_geom')]
        zones,gap = lattice(cfg['table'],max(block[:2]))
        keep,rejected = {},[]
        for n,zone in enumerate(zones):
            if not visible(e,zone,block[2]):
                ok,reason,metrics = False,'camera_fov',{}
            else:
                ok,reason,metrics = adaptive_screen(pilot,zone) if args.approach_mode=='adaptive' else screen(pilot,zone)
            zone.update(reason=reason,ik=metrics)
            if ok:
                keep[zone['row'],zone['column']] = zone
            else:
                rejected.append(zone)
            print(f"{n+1}/{len(zones)} row={zone['row']} col={zone['column']} {reason}",flush=True)
        for key in list(keep):
            if (key[0],-key[1]) not in keep:
                zone=keep.pop(key);zone['reason']='mirror_partner_rejected';rejected.append(zone)
        accepted = sorted(keep.values(),key=lambda z:(z['row'],z['column']))
        if len(accepted)<5:
            raise RuntimeError(f'Only {len(accepted)} valid zones; cannot spawn five blocks')
        for n,z in enumerate(accepted,1):
            z['id']=f'Z{n:02d}'
        rows=[]
        for row in sorted({z['row'] for z in accepted}):
            group=[z for z in accepted if z['row']==row]
            rows.append(dict(row=row,x_m=group[0]['center_m'][0],left=sum(z['column']<0 for z in group),
                             center=sum(z['column']==0 for z in group),right=sum(z['column']>0 for z in group),ids=[z['id'] for z in group]))
        table=cfg['table']
        inner=np.array([table['target_width_m'],table['target_length_m']])
        report=dict(schema=1,zones=accepted,rejected=rejected,rows=rows,block_size_m=block.tolist(),
                    target_center_m=table['target_center_m'][:2],target_inner_size_m=inner.tolist(),
                    target_outer_size_m=(inner+2*table['border_m']).tolist(),target_gap_m=gap,
                    min_center_distance_m=.075,spawn_offset_m=.004,spawn_yaw_deg=[-15,15],
                    scope='sampled native IK/contact feasibility, not grasp/transport success',approach_mode=args.approach_mode,
                    grasp_roll_offset_deg=args.grasp_roll_offset_deg,
                    show_zone_overlay=False,excluded_counts=dict(Counter(z['reason'] for z in rejected)))
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        audit(report)
        (args.output/'report.json').write_text(json.dumps(report,indent=2)+'\n')
        cfg['spawn_zones']=report
        cfg['initial_blocks']=sample_layout(report,0)
        cfg['show_zone_overlay']=False
        (args.output/'example_config.json').write_text(json.dumps(cfg,indent=2)+'\n')
        make_preview(pilot,report,args.output)
        print(json.dumps(dict(total_zones=len(accepted),rows=rows,audit=report['audit']),indent=2),flush=True)
    finally:
        if pilot.writer:
            pilot.writer.close()
        e.close()


def audit(report):
    zones=report['zones'];center=np.array(report['target_center_m'])
    coords={(z['row'],z['column']) for z in zones}
    assert all((i,-j) in coords for i,j in coords)
    seen={next(iter(coords))};frontier=list(seen)
    while frontier:
        i,j=frontier.pop()
        for di,dj in [(2,0),(-2,0),(0,2),(0,-2)]:
            neighbor=(i+di,j+dj)
            if neighbor in coords and neighbor not in seen:
                seen.add(neighbor);frontier.append(neighbor)
    assert seen==coords,'Disconnected usable zones'
    hole=np.array(report['target_outer_size_m'])/2+report['target_gap_m']
    for z in zones:
        dim=np.array(z['size_m']);xy=np.array(z['center_m'])
        assert np.all(dim/max(report['block_size_m'][:2])>=1.5-1e-9)
        assert np.all(dim/max(report['block_size_m'][:2])<=2+1e-9)
        assert np.any(abs(xy-center)-dim/2>=hole-1e-9)
    distance=float('inf');coverage=Counter()
    for seed in range(1000):
        layout=sample_layout(report,seed)
        assert len({r['zone_id'] for r in layout.values()})==5
        for item in layout.values():
            z=next(z for z in zones if z['id']==item['zone_id'])
            extent=abs(Rotation.from_euler('z',item['yaw_rad']).as_matrix()[:2,:2])@np.array(report['block_size_m'][:2])/2
            assert np.all(abs(np.array(item['position'][:2])-z['center_m'])+extent<=np.array(z['size_m'])/2-.001+1e-10)
        xy=np.array([r['position'][:2] for r in layout.values()])
        dist=np.linalg.norm(xy[:,None]-xy[None,:],axis=-1);np.fill_diagonal(dist,np.inf)
        distance=min(distance,float(dist.min()))
        assert dist.min()>=.075
        coverage.update(r['zone_id'] for r in layout.values())
    assert set(coverage)=={z['id'] for z in zones}
    report['audit']=dict(random_layouts=1000,min_center_distance_m=distance,all_zones_sampled=True,
                         coverage=dict(coverage),mirror_symmetry=True,connected=True,rotated_footprints_contained=True)


if __name__=='__main__':
    main()
