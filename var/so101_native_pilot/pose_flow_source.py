"""Sim-native version of the graduation recorder's named poses and transitions.

Uses the separate feasibility scene; never changes hardware runtime.json or the
Panda baseline. Scripted ground-truth expert, not a learned-policy evaluation.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation, Slerp

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.simulation.calibration import JOINTS
from lerobot.grad_project.simulation.so101_native_pilot import Pilot, recipe


def pose_recipe(layout):
    cfg = recipe(layout)
    root = lerobot_root()
    runtime = json.loads((root/'project/config/runtime.json').read_text())
    previous = json.loads((root/'project/config/simulation/so101_cad_contact_hard.json').read_text())
    cfg['pose_flow'] = {
        'source': 'project/config/runtime.json',
        'source_poses': runtime['poses'],
        'reference_offsets_deg': previous['joint_offsets_deg'],
        'observe_mapping': 'saved first5 motor values + existing visual calibration offsets, bounded by CAD limits; used only to define this pose',
        'stack_hover_tcp_m': [.27, 0, .17],
        'stack_hover_pitch_deg': -40.,
        'stack_hover_mapping': 'sim-native retargeting at goal centre,17cm height; not exact reproduction of saved encoder pose',
        'block_hover_height_m': .065,
        'return_each_block': True,
        'completion': 'observe arm configuration, gripper closed',
        'scope': 'two-block demonstration of original pose sequence; remaining three colours inactive',
    }
    return cfg


class PoseFlow(Pilot):
    def __init__(self, cfg, out, render):
        super().__init__(cfg, out, render)
        self.flow = cfg['pose_flow']
        self.mapping = {}
        for name in ('observe', 'task_complete'):
            saved = np.array([self.flow['source_poses'][name][j+'.pos'] for j in JOINTS])
            native = np.deg2rad(saved[:5] + self.flow['reference_offsets_deg'])
            bounded = np.clip(native, *self.bounds.T)
            grip = self.env.units.to_sim(saved)[5]
            self.mapping[name] = dict(source_motor_values=saved.tolist(),
                                      requested_native_rad=native.tolist(),
                                      native_rad=bounded.tolist(), gripper_rad=float(grip),
                                      limit_adjustment_deg=np.rad2deg(bounded-native).tolist())
        self.mapping['stack_hover'] = {
            'tcp_m': self.flow['stack_hover_tcp_m'],
            'pitch_deg': self.flow['stack_hover_pitch_deg'],
            'status': self.flow['stack_hover_mapping'],
        }
        (out/'pose_mapping.json').write_text(json.dumps(self.mapping, indent=2)+'\n')

    def snapshot(self, name):
        if not self.render:
            return
        import imageio.v2 as imageio
        for camera in ('top', 'wrist'):
            imageio.imwrite(self.out/f'{name}_{camera}.png', self.env.image(camera))

    def solve_pose(self, target, rotation):
        e, d = self.env, self.ikdata
        def residual(q):
            d.qpos[e.qpos_ids[:5]] = q
            mujoco.mj_forward(e.model, d)
            p, r = self.pose(d)
            return np.r_[10*(p-target), Rotation.from_matrix(rotation.T@r).as_rotvec()]
        fit = least_squares(residual, np.clip(self.q, *self.bounds.T), bounds=self.bounds.T,
                            max_nfev=100, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        error = residual(fit.x)
        if np.linalg.norm(error[:3]) > .025 or np.linalg.norm(error[3:]) > .06:
            raise RuntimeError(f'Pose IK infeasible target={np.asarray(target).tolist()}, error={error.tolist()}')
        self.q = fit.x.copy()
        return self.q.copy()

    @staticmethod
    def smooth(t):
        return t**3*(10-15*t+6*t*t)

    def joint_move(self, q, grip, phase, seconds=2.):
        start = self.env.data.qpos[self.env.qpos_ids].copy()
        for t in np.linspace(0, 1, round(seconds*30)):
            s = self.smooth(t)
            self.tick(start[:5]*(1-s)+q*s, start[5]*(1-s)+grip*s, phase)
        self.q = np.array(q).copy()
        self.hold(grip, phase+'_settle', .75)

    def named_pose(self, name, phase):
        p = self.mapping[name]
        q = np.array(p['native_rad'])
        self.joint_move(q, p['gripper_rad'], phase)
        error = np.rad2deg(self.env.data.qpos[self.env.qpos_ids[:5]]-q)
        self.events.append(dict(stage=phase, pose=name, max_joint_error_deg=float(abs(error).max()),
                                tcp=self.pose()[0].tolist()))
        if abs(error).max() > 2.:
            raise RuntimeError(f'{name} not reached: error={error.tolist()}deg')
        self.snapshot(phase)

    def cartesian_pose_move(self, target, rotation, grip, phase, seconds=2.5):
        start, r0 = self.pose()
        start = start.copy()
        rotations = Slerp([0,1], Rotation.from_matrix([r0, rotation]))
        for t in np.linspace(0, 1, round(seconds*30)):
            s = self.smooth(t)
            q = self.solve_pose(start*(1-s)+np.array(target)*s, rotations(s).as_matrix())
            self.tick(q, grip, phase)
        self.hold(grip, phase+'_settle', .5)

    def transfer(self, color, destination):
        e = self.env
        p = e.block_positions()[color].copy()
        r = e.data.xmat[e.id('body', 'block_'+color)].reshape(3,3)
        self.yaw = float(np.arctan2(r[1,0],r[0,0]))
        upright = Rotation.from_euler('z', self.yaw).as_matrix()
        # As in the real recorder: smooth joint macro from Observe to block hover.
        q = self.solve_pose(np.r_[p[:2], self.flow['block_hover_height_m']], upright)
        self.joint_move(q, .95, color+'_block_hover', 3.)
        self.events.append(dict(stage='block_hover', color=color, tcp=self.pose()[0].tolist()))
        self.snapshot(color+'_block_hover')
        self.move([*p[:2], .011], .95, color+'_pick_descend')
        for grip in np.linspace(.95,-.174,45):
            self.tick(self.q, grip, color+'_close')
        self.hold(-.174, color+'_grasp_settle', .5)
        self.move([*p[:2], .075], -.174, color+'_lift')
        lifted = all(row['blocks'][color][2] > .045 and row['contacts'][color]['fixed'] and
                     row['contacts'][color]['moving'] and not row['contacts'][color]['support']
                     for row in self.trace[-15:])
        self.events.append(dict(stage='lift', color=color, success=bool(lifted)))
        if not lifted:
            raise RuntimeError(f'{color}: failed bilateral-contact lift')
        self.snapshot(color+'_lift')
        if self.task == 'stack':
            # Fixed central high hover, unlike Task1's direct trip to its slot.
            rotation = Rotation.from_euler('y', self.flow['stack_hover_pitch_deg'], degrees=True).as_matrix()
            q = self.solve_pose(np.array(self.flow['stack_hover_tcp_m']), rotation)
            self.mapping['stack_hover']['native_rad'] = q.tolist()
            self.joint_move(q, -.174, color+'_stack_hover', 3.)
            self.events.append(dict(stage='stack_hover', color=color, tcp=self.pose()[0].tolist(),
                                    target_tcp=self.flow['stack_hover_tcp_m']))
            self.snapshot(color+'_stack_hover')
            if not self.contact_info()[0][color]['robot'] or e.block_positions()[color][2] < .08:
                raise RuntimeError(f'{color}: lost block during stack-hover transit')
            # Straight central descent while gradually bringing the fingers upright.
            # At this stage the block is still held; the object is never repositioned.
            self.yaw = 0.
            self.cartesian_pose_move([.27,0,.065], np.eye(3), -.174, color+'_stack_vertical_descent', 3.)
        else:
            offset = self.pose()[0] - e.block_positions()[color]
            self.move([*(np.array(destination[:2])+offset[:2]), .075+offset[2]], -.174,
                      color+'_slot_transport')
        # Correct the small measured in-gripper offset before final placement.
        offset = self.pose()[0] - e.block_positions()[color]
        target = np.array(destination) + offset
        self.move(target+[0,0,.001], -.174, color+'_place', 2.5)
        for grip in np.linspace(-.174,.95,45):
            self.tick(self.q, grip, color+'_open')
        self.snapshot(color+'_placed')
        self.move([*target[:2], .065], .95, color+'_clearance_lift')
        if color == list(self.destinations)[-1]:
            self.named_pose('task_complete', 'task_complete')
        else:
            self.named_pose('observe', color+'_return_observe')

    def validate(self):
        tail = self.trace[-150:]
        valid = []
        for row in tail:
            pos = row['blocks']
            ok = all(row['upright'][c] > np.cos(np.deg2rad(10)) and not row['contacts'][c]['robot']
                     and row['contacts'][c]['support'] and np.linalg.norm(np.array(row['tcp'])-pos[c]) > .08
                     for c in self.destinations)
            for c, target in self.destinations.items():
                ok &= abs(pos[c][2]-target[2]) < .003
                if self.task == 'slot':
                    lo, hi = np.array(row['xy_bounds'][c])
                    ok &= bool(np.all(lo >= np.array(target[:2])-.024) and np.all(hi <= np.array(target[:2])+.024))
                else:
                    ok &= np.linalg.norm(np.array(pos[c][:2])-target[:2]) < .008
            if self.task == 'stack':
                ok &= np.linalg.norm(np.array(pos['yellow'][:2])-pos['red'][:2]) < .006
                ok &= 'block_red_geom' in row['contacts']['yellow']['support_names']
            valid.append(bool(ok))
        drift = max(float(np.max(np.linalg.norm(np.array([r['blocks'][c] for r in tail])-tail[0]['blocks'][c],axis=1)))
                    for c in self.destinations)
        return dict(success=all(valid) and drift<.002, stable_valid_frames=sum(valid),
                    stable_required_frames=150, drift_m=drift, destinations=self.destinations)

    def run(self, task):
        self.task = task
        self.destinations = {'red':[.27, -.05 if task=='slot' else 0, .01],
                             'yellow':[.27, .05 if task=='slot' else 0, .01 if task=='slot' else .03]}
        pose = self.mapping['observe']
        self.q = np.array(pose['native_rad'])
        self.env.set_pose(self.env.units.from_sim(np.r_[self.q,pose['gripper_rad']]))
        self.hold(pose['gripper_rad'], 'initial_observe', 1.5)
        self.snapshot('initial_observe')
        for color, target in self.destinations.items():
            self.transfer(color,target)
        self.hold(self.mapping['task_complete']['gripper_rad'],'stability_5s',5)
        return self.validate()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output',type=Path,required=True)
    parser.add_argument('--task',choices=['slot','stack'],required=True)
    parser.add_argument('--layout-index',type=int,choices=[0,1,2],default=0)
    parser.add_argument('--render',action='store_true')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cfg=pose_recipe(args.layout_index)
    pilot=PoseFlow(cfg,args.output,args.render)
    result=dict(task=args.task,layout_index=args.layout_index,success=False,
                scope='scripted sim-native pose sequence, not learned model or real calibration')
    try:
        result.update(pilot.run(args.task))
    except RuntimeError as exc:
        result['error']=str(exc)
    finally:
        result['events']=pilot.events
        result['sim_seconds']=float(pilot.env.data.time)
        result['max_finger_penetration_m']=max((r['max_finger_penetration_m'] for r in pilot.trace),default=0.)
        result['final_positions']={c:p.tolist() for c,p in pilot.env.block_positions().items()}
        (args.output/'trace.json').write_text(json.dumps(pilot.trace))
        (args.output/'result.json').write_text(json.dumps(result,indent=2)+'\n')
        (args.output/'pose_mapping.json').write_text(json.dumps(pilot.mapping,indent=2)+'\n')
        pilot.close()
    print(json.dumps(result,indent=2),flush=True)


if __name__=='__main__':
    main()
