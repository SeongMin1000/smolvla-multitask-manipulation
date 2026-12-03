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


def pose_recipe(layout, grasp_roll_offset_deg=-90.):
    cfg = recipe(layout)
    root = lerobot_root()
    runtime = json.loads((root/'project/config/runtime.json').read_text())
    previous = json.loads((root/'project/config/simulation/so101_cad_contact_hard.json').read_text())
    cfg['pose_flow'] = {
        'source': 'project/config/runtime.json',
        'source_poses': runtime['poses'],
        'reference_offsets_deg': previous['joint_offsets_deg'],
        'observe_mapping': 'saved first5 motor values + existing visual calibration offsets, bounded by CAD limits; used only to define this pose',
        'stack_hover_block_center_m': [.27, 0, .075],
        'stack_hover_pitch_deg': 0.,
        'stack_hover_mapping': 'upright at7.5cm; TCP offset compensates actual in-hand block position; vertical descent without pitching',
        'block_hover_height_m': .065,
        'approach_fixed_finger_clearance_m': .005,
        'approach_open_rad': 1.15,
        'post_grasp_lift_m': .015,
        'slot_arc_peak_block_center_m': .060,
        'grasp_roll_offset_deg': float(grasp_roll_offset_deg),
        'align_slot_yaw': bool(grasp_roll_offset_deg != 0.),
        'roll_reference': 'quarter-turn grasp-axis candidate toward original dataset convention; not an exact real/sim calibration',
        'motion_revision': 'v3 consistent grasp/transport roll; observe mapping retained',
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
            'block_center_m': self.flow['stack_hover_block_center_m'],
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

    def cartesian_pose_move(self, target, rotation, grip, phase, seconds=2.5, settle=.5):
        start, r0 = self.pose()
        start = start.copy()
        rotations = Slerp([0,1], Rotation.from_matrix([r0, rotation]))
        for t in np.linspace(0, 1, round(seconds*30)):
            s = self.smooth(t)
            q = self.solve_pose(start*(1-s)+np.array(target)*s, rotations(s).as_matrix())
            self.tick(q, grip, phase)
        if settle:
            self.hold(grip, phase+'_settle', settle)

    def tick(self, q, grip, phase):
        super().tick(q, grip, phase)
        r = self.pose()[1]
        self.trace[-1]['gripper_tilt_deg'] = float(np.rad2deg(np.arccos(np.clip(r[2,2],-1,1))))

    def finger_clearance(self, color):
        """Certified lower bound from mesh bounds in the block's oriented frame.

        Unlike a mesh-distance GJK query this does not return a spurious zero on
        nearly parallel convex faces. Distance between containing boxes cannot
        exceed the actual surface separation. Zero is conservative, not contact.
        """
        e = self.env
        # Query a fresh kinematic snapshot, not mj_step's pre-integration caches.
        query = mujoco.MjData(e.model)
        query.qpos[:] = e.data.qpos
        mujoco.mj_forward(e.model, query)
        block = e.id('geom', 'block_'+color+'_geom')
        block_rotation = query.geom_xmat[block].reshape(3,3)
        block_center = query.geom_xpos[block]
        half_size = e.model.geom_size[block]
        distances = {'fixed': [], 'moving': []}
        for part in e.config['finger_contact_parts']:
            side = 'fixed' if part['name'].startswith('fixed') else 'moving'
            geom = e.id('geom', part['name'])
            mesh = e.model.geom_dataid[geom]
            first = e.model.mesh_vertadr[mesh]
            vertices = e.model.mesh_vert[first:first+e.model.mesh_vertnum[mesh]]
            world = vertices@query.geom_xmat[geom].reshape(3,3).T+query.geom_xpos[geom]
            local = (world-block_center)@block_rotation
            separation = np.maximum(local.min(0)-half_size,-half_size-local.max(0))
            distances[side].append(float(np.linalg.norm(np.maximum(separation,0))))
        return {k: min(v) for k,v in distances.items()}

    def object_path(self, color, target, rotation, phase, seconds, peak=None, settle=.25):
        """One continuous Cartesian path of the held block, using motor commands only.

        peak selects a parabolic arch; otherwise a single direct transit. The
        measured in-hand offset is transformed with the interpolated rotation.
        """
        e = self.env
        start = e.block_positions()[color].copy()
        tcp, r0 = self.pose()
        local_offset = r0.T @ (start-tcp)
        target = np.array(target,dtype=float)
        rotations = Slerp([0,1],Rotation.from_matrix([r0,rotation]))
        # Exact maximum height of linear z + 4*h*s*(1-s) is peak.
        dz = target[2]-start[2]
        if peak is not None:
            a = peak-(start[2]+target[2])/2
            if peak < max(start[2],target[2]):
                raise ValueError('Arc peak is below an endpoint')
            h = (a+np.sqrt(max(0,a*a-dz*dz/4)))/2
        else:
            h = 0.
        for t in np.linspace(0,1,round(seconds*30)):
            s = self.smooth(t)
            desired = start*(1-s)+target*s
            desired[2] += 4*h*s*(1-s)
            rot = rotations(s).as_matrix()
            q = self.solve_pose(desired-rot@local_offset,rot)
            self.tick(q,-.174,phase)
            self.trace[-1]['planned_block_position'] = desired.tolist()
            self.trace[-1]['transport_color'] = color
        if settle:
            self.hold(-.174,phase+'_settle',settle)

    def transfer(self, color, destination):
        e = self.env
        p = e.block_positions()[color].copy()
        r = e.data.xmat[e.id('body', 'block_'+color)].reshape(3,3)
        self.yaw = float(np.arctan2(r[1,0],r[0,0]))+np.deg2rad(self.flow.get('grasp_roll_offset_deg',0.))
        upright = Rotation.from_euler('z', self.yaw).as_matrix()
        grip_open = self.flow['approach_open_rad']
        approach_xy = p[:2]-(upright@np.array([self.flow['approach_fixed_finger_clearance_m'],0,0]))[:2]
        # As in the real recorder: smooth joint macro from Observe to block hover.
        q = self.solve_pose(np.r_[approach_xy, self.flow['block_hover_height_m']], upright)
        self.joint_move(q, grip_open, color+'_block_hover', 3.)
        self.events.append(dict(stage='block_hover', color=color, tcp=self.pose()[0].tolist()))
        self.snapshot(color+'_block_hover')
        descent_start = len(self.trace)
        self.move([*approach_xy, .011], grip_open, color+'_pick_descend')
        clearance = self.finger_clearance(color)
        touched = sum(row['contacts'][color]['robot'] for row in self.trace[descent_start:])
        self.events.append(dict(stage='pregrasp_clearance',color=color,clearance_m=clearance,
                                clearance_measure='conservative mesh-bound separation in oriented block frame',
                                descent_contact_frames=int(touched)))
        self.snapshot(color+'_pregrasp_clearance')
        if touched or min(clearance.values()) < .003:
            raise RuntimeError(f'{color}: insufficient pregrasp clearance {clearance}; contact frames={touched}')
        for grip in np.linspace(grip_open,-.174,45):
            self.tick(self.q, grip, color+'_close')
        self.hold(-.174, color+'_grasp_settle', .5)
        # Only15mm to clear the table; horizontal transport starts immediately afterwards.
        start_tcp = self.pose()[0].copy()
        self.cartesian_pose_move(start_tcp+[0,0,self.flow['post_grasp_lift_m']],upright,-.174,
                                 color+'_short_lift',.8,settle=.1)
        lifted = all(row['blocks'][color][2] > .020 and row['contacts'][color]['fixed'] and
                     row['contacts'][color]['moving'] and not row['contacts'][color]['support']
                     for row in self.trace[-3:])
        self.events.append(dict(stage='lift', color=color, success=bool(lifted)))
        if not lifted:
            raise RuntimeError(f'{color}: failed bilateral-contact lift')
        self.snapshot(color+'_lift')
        if self.task == 'stack':
            # One smooth diagonal transit; wrist stays upright at the destination.
            rotation = Rotation.from_euler('z',self.flow.get('grasp_roll_offset_deg',0.),degrees=True).as_matrix()
            self.object_path(color,self.flow['stack_hover_block_center_m'],rotation,color+'_stack_hover',3.)
            self.mapping['stack_hover']['native_rad'] = self.q.tolist()
            self.events.append(dict(stage='stack_hover', color=color, tcp=self.pose()[0].tolist(),
                                    block_center=e.block_positions()[color].tolist(),
                                    target_block_center=self.flow['stack_hover_block_center_m']))
            self.snapshot(color+'_stack_hover')
            if not self.contact_info()[0][color]['robot'] or e.block_positions()[color][2] < .06:
                raise RuntimeError(f'{color}: lost block during stack-hover transit')
            self.yaw = np.deg2rad(self.flow.get('grasp_roll_offset_deg',0.))
            self.object_path(color,np.array(destination)+[0,0,.001],rotation,
                             color+'_stack_vertical_descent',2.5)
        else:
            placement = (Rotation.from_euler('z',self.flow.get('grasp_roll_offset_deg',0.),degrees=True).as_matrix()
                         if self.flow.get('align_slot_yaw',False) else upright)
            self.object_path(color,np.array(destination)+[0,0,.001],placement,color+'_slot_arc',4.,
                             peak=self.flow['slot_arc_peak_block_center_m'])
            if self.flow.get('align_slot_yaw',False):
                self.yaw = np.deg2rad(self.flow.get('grasp_roll_offset_deg',0.))
        for grip in np.linspace(-.174,grip_open,45):
            self.tick(self.q, grip, color+'_open')
        self.snapshot(color+'_placed')
        target = self.pose()[0].copy()
        self.move([*target[:2], .065], grip_open, color+'_clearance_lift')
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
    parser.add_argument('--grasp-roll-offset-deg',type=float,default=-90.,help='Grasp axis around local upright wrist; 0 reproduces approved v2, -90 is dataset-direction candidate')
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=False)
    cfg=pose_recipe(args.layout_index,args.grasp_roll_offset_deg)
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
