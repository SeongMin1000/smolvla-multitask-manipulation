#!/usr/bin/env python3
"""Project recorded-observation prediction error toward same-color Task1 slots.

URDF FK only: no motor execution, contact dynamics or simulated rollout.
Positive signed displacement means toward the slot, relative to the Task2
demonstration at the same frame. It does not establish why an error arose.
"""
import argparse
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd

from analyze_smolvla_transport_direction import COLORS, JOINTS, release_frame, table
from analyze_smolvla_gradient_conflict import TASK1_EPISODE_RANGES


def rotation(axis, angle):
    axis = np.asarray(axis, dtype=float)
    axis /= np.linalg.norm(axis)
    x, y, z = axis
    cross = np.array([[0,-z,y],[z,0,-x],[-y,x,0]])
    angle = np.asarray(angle)
    return (np.eye(3) + np.sin(angle)[...,None,None]*cross
            + (1-np.cos(angle))[...,None,None]*(cross@cross))


class URDFFK:
    def __init__(self, path):
        root = ET.parse(path).getroot()
        by_child = {j.find('child').attrib['link']: j for j in root.findall('joint')}
        chain, child = [], 'gripper_frame_link'
        while child in by_child:
            joint = by_child[child]
            chain.append(joint)
            child = joint.find('parent').attrib['link']
        assert child == 'base_link'
        self.chain = []
        names = [name.removesuffix('.pos') for name in JOINTS]
        for joint in reversed(chain):
            origin = joint.find('origin')
            xyz = np.fromstring(origin.attrib.get('xyz','0 0 0'), sep=' ')
            r,p,y = np.fromstring(origin.attrib.get('rpy','0 0 0'), sep=' ')
            matrix = np.eye(4)
            matrix[:3,:3] = rotation([0,0,1],y)@rotation([0,1,0],p)@rotation([1,0,0],r)
            matrix[:3,3] = xyz
            name, kind = joint.attrib['name'], joint.attrib['type']
            assert kind in ['fixed','revolute','continuous']
            index = None if kind == 'fixed' else names.index(name)
            axis = np.fromstring(joint.find('axis').attrib['xyz'],sep=' ') if index is not None else None
            self.chain.append((name,matrix,index,axis))
        assert [v[0] for v in self.chain if v[2] is not None] == names

    def transform(self, degrees):
        degrees = np.asarray(degrees,dtype=float)
        output = np.broadcast_to(np.eye(4),degrees.shape[:-1]+(4,4)).copy()
        for _,origin,index,axis in self.chain:
            output = output@origin
            if index is not None:
                joint = np.broadcast_to(np.eye(4),output.shape).copy()
                joint[...,:3,:3] = rotation(axis,np.deg2rad(degrees[...,index]))
                output = output@joint
        return output

    def points(self, degrees, offset=0.):
        transform = self.transform(degrees)
        return transform[...,:3,3] + transform[...,:3,2]*offset

    def validate(self):
        q = np.random.default_rng(42).uniform(-70,70,(32,6))
        batched = self.transform(q)
        # Independent scalar point recursion, traversing the chain backwards.
        scalar = []
        for row in q:
            point = np.zeros(3)
            for _,origin,index,axis in reversed(self.chain):
                if index is not None:
                    point = rotation(axis,np.deg2rad(row[index]))@point
                point = origin[:3,:3]@point+origin[:3,3]
            scalar.append(point)
        error = float(np.max(np.abs(batched[:,:3,3]-scalar)))
        assert error < 1e-12
        assert np.allclose(np.linalg.det(batched[:,:3,:3]),1)
        modified = q.copy();modified[:,5] += 40
        assert np.array_equal(self.points(q),self.points(modified))
        # Shoulder pan rotates all downstream points around its URDF axis.
        _,origin,_,axis = self.chain[0]
        world_axis = origin[:3,:3]@axis
        eps = 1e-3
        plus,minus = q.copy(),q.copy();plus[:,0]+=eps;minus[:,0]-=eps
        numerical = (self.points(plus)-self.points(minus))/(2*np.deg2rad(eps))
        expected = np.cross(world_axis,self.points(q)-origin[:3,3])
        assert np.max(np.abs(numerical-expected)) < 1e-8
        return dict(vector_scalar_position_max_error_m=error,rotation_determinants_one=True,
                    gripper_command_does_not_change_frame=True,pan_analytical_jacobian_check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--evaluation',type=Path,required=True)
    parser.add_argument('--urdf',type=Path,required=True)
    parser.add_argument('--output-dir',type=Path,required=True)
    args = parser.parse_args()
    out = args.output_dir;out.mkdir(parents=True,exist_ok=False)
    fk = URDFFK(args.urdf)
    validation = fk.validate()
    manifest = json.loads((args.evaluation/'manifest.json').read_text())
    segments = pd.read_csv(args.evaluation/'segments.csv')
    clean = Path('eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1')
    branch = Path('/home/eslab/.cache/huggingface/lerobot/eslab1234')
    roots = {'clean':clean,'branch':branch/'smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged'}
    actions = {}
    clean_data = table(clean)
    for source,raw in [('clean',clean_data),('branch',table(roots['branch']))]:
        actions[source] = {int(ep):np.stack(part.sort_values('frame_index').action) for ep,part in raw.groupby('episode_index')}
    # Historical observe only gates release detection, not FK coordinates.
    import subprocess
    runtime = json.loads(subprocess.check_output(['git','show','71c125aa3:project/config/runtime.json']))
    observe = np.array([runtime['poses']['observe'][k] for k in JOINTS])
    masks = json.loads((clean/'meta/rwfm_learn_segments.json').read_text())['episodes']
    slot_poses = {s:{c:[] for c in COLORS} for s in roots}
    for ep in range(353):
        a = actions['clean'][ep]
        for cycle in masks[str(ep)]['cycles']:
            release = release_frame(a,cycle['mask_start_frame'],cycle['mask_end_frame'],observe)
            if release is not None:slot_poses['clean'][COLORS[cycle['cycle_index']-1]].append(a[release])
    t1 = table(branch/'smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged')
    for ep,part in t1.groupby('episode_index'):
        color = next(c for c,(lo,hi) in TASK1_EPISODE_RANGES.items() if lo<=ep<=hi)
        a = np.stack(part.sort_values('frame_index').action)
        # A held block can require a gripper command around 20, so an absolute
        # "closed <=12" gate would wrongly discard many valid placements.
        # Search after the last near-minimum grip command, before final opening.
        held = np.flatnonzero(a[:,5] <= a[:,5].min()+1.)
        release = release_frame(a,int(held[-1])+1,len(a),observe)
        if release is not None:slot_poses['branch'][color].append(a[release])
    for s in slot_poses:
        for c in COLORS:assert len(slot_poses[s][c]) > 0
    calibration = json.loads(Path('project/config/table_calibration_points.json').read_text())
    xyz = np.array([p['robot_xyz_m'] for p in calibration['points']])
    _,_,vh = np.linalg.svd(xyz-xyz.mean(0));normal = vh[-1]
    if normal[2]<0:normal *= -1
    planes = {'base_xy':np.array([0.,0.,1.]),'calibrated_table':normal}
    slots, slot_rows = {},[]
    for offset in [0.,-.02,.02]:
        slots[offset] = {}
        for source in roots:
            slots[offset][source] = {}
            for color,poses in slot_poses[source].items():
                points = fk.points(poses,offset)
                median = np.median(points,axis=0)
                slots[offset][source][color] = median
                slot_rows.append(dict(source=source,color=color,tcp_local_z_offset_m=offset,count=len(poses),
                    x_m=median[0],y_m=median[1],z_m=median[2],
                    position_spread_p95_mm=float(np.quantile(np.linalg.norm(points-median,axis=1),.95)*1000)))
    pd.DataFrame(slot_rows).to_csv(out/'task1_slot_references.csv',index=False)
    indices = {}
    for i,p in enumerate(manifest['plan']):indices.setdefault(p['segment_id'],[]).append(i)
    rows = []
    for spec in manifest['config']['model']:
        label = spec.split('=',1)[0]
        predicted = np.load(args.evaluation/f'{label}_actions.npy',mmap_mode='r')
        for seg in segments.to_dict('records'):
            start,stop,release = [int(seg[k]) for k in ['start_frame','end_frame','release_frame']]
            ref = actions[seg['source']][seg['episode']][start:stop+1]
            dense = np.full_like(ref,np.nan)
            for i in indices[seg['segment_id']]:
                p = manifest['plan'][i];n=p['short_horizon'];begin=p['frame']-start
                dense[begin:begin+n] = predicted[i,:n]
            assert np.isfinite(dense).all()
            for offset in slots:
                actual = fk.points(dense,offset);truth=fk.points(ref,offset)
                target = truth[release-start]
                slot = slots[offset][seg['source']][seg['color']]
                for plane,normal in planes.items():
                    projection = np.eye(3)-np.outer(normal,normal)
                    axis = projection@(slot-target)
                    distance = np.linalg.norm(axis)
                    valid_axis = distance > .005
                    axis = axis/distance if valid_axis else np.full(3,np.nan)
                    error = (actual-truth)@projection
                    signed = error@axis*1000
                    cross = error@np.cross(normal,axis)*1000
                    magnitude = np.linalg.norm(error,axis=1)*1000
                    for phase,mask in [('whole',np.ones(len(ref),bool)),('early',np.arange(len(ref))<len(ref)/3),
                                       ('near_release',(np.arange(len(ref))>=max(0,release-start-14))&(np.arange(len(ref))<=release-start))]:
                        s=signed[mask];m=magnitude[mask];reliable=m>1
                        rows.append(dict(model=label,source=seg['source'],episode=seg['episode'],color=seg['color'],
                            segment_id=seg['segment_id'],plane=plane,tcp_offset_m=offset,phase=phase,frames=int(mask.sum()),
                            signed_toward_slot_mm=float(s.mean()),abs_along_slot_mm=float(np.abs(s).mean()),
                            perpendicular_mae_mm=float(np.abs(cross[mask]).mean()),planar_rmse_mm=float(np.sqrt((m*m).mean())),
                            toward_fraction=float((s>0).mean()) if valid_axis else None,
                            toward_over_1mm_fraction=float((s>1).mean()) if valid_axis else None,
                            mean_alignment_cosine=float((s[reliable]/m[reliable]).mean()) if reliable.any() else None,
                            slot_target_separation_mm=float(distance*1000),direction_identifiable=valid_axis))
    scores=pd.DataFrame(rows);scores.to_csv(out/'segment_scores.csv',index=False)
    keys=['model','source','color','plane','tcp_offset_m','phase']
    metrics=['signed_toward_slot_mm','abs_along_slot_mm','perpendicular_mae_mm','planar_rmse_mm','toward_fraction','toward_over_1mm_fraction','mean_alignment_cosine']
    summary=scores.groupby(keys,as_index=False)[metrics].mean()
    nominal=scores[(scores.plane=='calibrated_table')&(scores.tcp_offset_m==0)]
    rng=np.random.default_rng(20261015);uncertainty=[]
    for key,group in nominal.groupby(['model','source','color','phase']):
        values=group.signed_toward_slot_mm.dropna().to_numpy()
        boot=rng.choice(values,(5000,len(values)),replace=True).mean(1) if len(values) else np.array([np.nan])
        uncertainty.append(dict(zip(['model','source','color','phase'],key))|dict(episodes=len(values),ci_low_mm=np.quantile(boot,.025),ci_high_mm=np.quantile(boot,.975)))
    summary=summary.merge(pd.DataFrame(uncertainty),on=['model','source','color','phase'],how='left')
    summary.to_csv(out/'summary_by_color.csv',index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    selected=summary[(summary.plane=='calibrated_table')&(summary.tcp_offset_m==0)&(summary.source=='branch')]
    fig,axes=plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    labels=[s.split('=',1)[0] for s in manifest['config']['model']]
    for ax,phase in zip(axes,['whole','near_release']):
        for i,color in enumerate(['Green','Wood']):
            p=selected[(selected.color==color)&(selected.phase==phase)].set_index('model').loc[labels]
            x=np.arange(len(labels))+(i-.5)*.3
            ax.errorbar(x,p.signed_toward_slot_mm,yerr=np.stack([p.signed_toward_slot_mm-p.ci_low_mm,p.ci_high_mm-p.signed_toward_slot_mm]),fmt='o',capsize=3,label=color)
        ax.axhline(0,color='black',linewidth=1);ax.set_xticks(np.arange(len(labels)),labels,rotation=30);ax.set_title(phase);ax.set_ylabel('URDF signed error toward Task1 slot (mm)');ax.grid(alpha=.2);ax.legend()
    fig.savefig(out/'slot_direction_green_wood.png',dpi=160);plt.close(fig)
    validation.update(urdf=str(args.urdf),urdf_sha256=hashlib.sha256(args.urdf.read_bytes()).hexdigest(),
        chain=[v[0] for v in fk.chain],table_plane_normal=planes['calibrated_table'].tolist(),
        models=labels,segments_per_model=len(segments),contexts_per_model=len(manifest['plan']),
        definition='Positive dot product of planar FK(prediction)-FK(demonstration) with direction from Task2 demonstration release to same-color Task1 median release position.',
        uncertainty='Episode bootstrap, fixed models and one noise seed per context. Does not cover Task1 slot-reference estimation, calibration, training seed or hardware uncertainty.',
        limitations=['URDF candidate found on this machine; its exact identity with the historical robot-PC URDF has not been established.',
        'Uses gripper_frame_link; +/-20mm local Z offsets and base XY plane are sensitivity checks, not measured block geometry.',
        'Direction undefined where Task1/Task2 reference positions are separated by at most 5mm; these rows retain planar magnitude but omit directional scores.',
        'Recorded observations refreshed every five frames; no predicted actions propagated to the next observation.',
        'Direction alignment is not proof of cross-task interference or physical block displacement.'])
    validation['source_sha256'] = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    (out/'analysis_source.py').write_bytes(Path(__file__).read_bytes())
    (out/'validation.json').write_text(json.dumps(validation,indent=2))
    print(selected[selected.color.isin(['Green','Wood'])][['model','color','phase','signed_toward_slot_mm','planar_rmse_mm','ci_low_mm','ci_high_mm']].round(3).to_string(index=False))


if __name__=='__main__':main()
