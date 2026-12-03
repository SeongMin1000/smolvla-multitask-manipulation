"""Isolated sim-native SO-101 scripted manipulation feasibility experiment.

No trained policy, historical encoder fitting, object attachment or object reset
after initialization. IK uses a separate MjData; rollout uses actuator controls.
"""

import argparse
import json
from pathlib import Path

import mujoco
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.simulation.calibration import COLORS
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.scene import build


def recipe(layout_index=0):
    cfg = json.loads((lerobot_root() / 'project/config/simulation/so101_cad_contact_hard.json').read_text())
    cfg['joint_offsets_deg'] = [0] * 5
    cfg.pop('joint_limits_deg', None)
    cfg.pop('initial_held_color', None)
    cfg['robot_base_position_m'] = [0, 0, 0]
    cfg['initial_state'] = [0, -15, 10, 80, 3, 60]
    cfg['finger_block_contact']['friction'] = [.5, .5, .005, .0001, .0001]
    cfg['block_friction'] = [.5, .005, .0001]
    for i, c in enumerate(COLORS):
        cfg['initial_blocks'][c] = dict(position=[.40, -.27 + .06 * i, .0101], yaw_rad=0.)
    cfg['initial_blocks']['red']['position'] = [.20, -.075, .0101]
    cfg['initial_blocks']['yellow']['position'] = [.20, .075, .0101]
    layouts = [(0., 0., 0.), (.015, .010, 12.), (-.010, -.010, -12.)]
    dx, dy, yaw = layouts[layout_index]
    for c in ('red', 'yellow'):
        cfg['initial_blocks'][c]['position'][0] += dx
        cfg['initial_blocks'][c]['position'][1] += dy
        cfg['initial_blocks'][c]['yaw_rad'] = float(np.deg2rad(yaw))
    cfg['pilot'] = dict(scope='sim-native scripted feasibility, not real-robot calibration or policy evaluation',
                        control='30Hz joint targets + bounded gravity feedforward; 600Hz physics',
                        finger_friction=.5, block_size_m=[.04, .04, .02],
                        held_local_m=[.012, 0, -.098], layout_index=layout_index,
                        note='CAD-native joint limits; old encoder offsets/expanded limits not used. Other three blocks are inactive.')
    return cfg


class Pilot:
    def __init__(self, cfg, out, render):
        self.out = out
        self.env = e = SO101Environment(build(cfg, out / 'scene'), cfg, render)
        self.ikdata = mujoco.MjData(e.model)
        self.gid = e.id('body', 'gripper')
        self.local = np.array(cfg['pilot']['held_local_m'])
        self.yaw = 0.
        self.q = e.data.qpos[e.qpos_ids[:5]].copy()
        self.bounds = e.model.jnt_range[e.joint_ids[:5]]
        self.trace, self.events = [], []
        self.render = render
        self.writer = None
        if render:
            import imageio.v2 as imageio
            self.writer = imageio.get_writer(str(out / 'rollout.mp4'), fps=15, codec='libx264', quality=7)

    def pose(self, data=None):
        d = self.env.data if data is None else data
        r = d.xmat[self.gid].reshape(3, 3)
        return d.xpos[self.gid] + r @ self.local, r

    def ik(self, target):
        e, d = self.env, self.ikdata
        def residual(q):
            d.qpos[e.qpos_ids[:5]] = q
            mujoco.mj_forward(e.model, d)
            p, r = self.pose(d)
            goal = Rotation.from_euler('z', self.yaw).as_matrix()
            return np.r_[10 * (p - target), Rotation.from_matrix(goal.T @ r).as_rotvec()]
        result = least_squares(residual, np.clip(self.q, *self.bounds.T), bounds=self.bounds.T,
                               max_nfev=60, ftol=1e-9, xtol=1e-9, gtol=1e-9)
        err = residual(result.x)
        if np.linalg.norm(err[:3]) > .025 or np.linalg.norm(err[3:]) > .06:
            raise RuntimeError(f'IK unreachable target={target.tolist()} residual={err.tolist()}')
        self.q = result.x
        return result.x.copy()

    def contact_info(self):
        e = self.env
        result = {c: {'fixed': False, 'moving': False, 'support': False,
                      'robot': False, 'support_names': []} for c in COLORS}
        depth = 0.
        for contact in e.data.contact:
            names = [mujoco.mj_id2name(e.model, mujoco.mjtObj.mjOBJ_GEOM, int(g)) or ''
                     for g in (contact.geom1, contact.geom2)]
            for c in COLORS:
                if 'block_' + c + '_geom' not in names:
                    continue
                other = names[1] if names[0] == 'block_' + c + '_geom' else names[0]
                other_geom = contact.geom2 if names[0] == 'block_' + c + '_geom' else contact.geom1
                body = int(e.model.geom_bodyid[other_geom])
                while body > 0:
                    if body == e.id('body', 'base'):
                        result[c]['robot'] = True
                    body = int(e.model.body_parentid[body])
                if other.startswith('fixed_pad'):
                    result[c]['fixed'] = True
                if other.startswith('moving_pad'):
                    result[c]['moving'] = True
                if ('table' in other or 'paper' in other or 'board' in other or other.startswith('block_')):
                    result[c]['support'] = True
                    if other not in result[c]['support_names']:
                        result[c]['support_names'].append(other)
                if other.startswith(('fixed_pad', 'moving_pad')):
                    depth = max(depth, -float(contact.dist))
        return result, depth

    def tick(self, q, grip, phase):
        e = self.env
        target = np.r_[q, grip]
        # Feedforward modifies the motor reference; torque limits remain active.
        compensation = e.data.qfrc_bias[e.dof_ids] / e.model.actuator_gainprm[e.actuator_ids, 0]
        compensation[-1] = 0
        target += compensation
        limits = e.model.actuator_ctrlrange[e.actuator_ids]
        target = np.clip(target, *limits.T)
        e.step(e.units.from_sim(target))
        contacts, depth = self.contact_info()
        blocks = e.block_positions()
        upright = {c: float(e.data.xmat[e.id('body', 'block_' + c)].reshape(3, 3)[2, 2]) for c in COLORS}
        corners = np.array([[x, y, z] for x in (-.02, .02) for y in (-.02, .02) for z in (-.01, .01)])
        bounds = {}
        for c in ('red', 'yellow'):
            r = e.data.xmat[e.id('body', 'block_' + c)].reshape(3, 3)
            world = corners @ r.T + blocks[c]
            bounds[c] = [world[:, :2].min(0).tolist(), world[:, :2].max(0).tolist()]
        self.trace.append(dict(time=float(e.data.time), phase=phase, command_rad=target.tolist(),
                               joints_rad=e.data.qpos[e.qpos_ids].tolist(), tcp=self.pose()[0].tolist(),
                               blocks={c: p.tolist() for c, p in blocks.items()}, upright=upright,
                               contacts=contacts, xy_bounds=bounds, max_finger_penetration_m=depth))
        if self.writer and len(self.trace) % 2 == 0:
            import cv2
            frame = np.concatenate([e.image('top'), e.image('wrist')], axis=1)
            cv2.putText(frame, f'{phase}  t={e.data.time:.1f}s', (10, 28), 0, .7, (255, 255, 255), 2)
            self.writer.append_data(frame)

    def move(self, target, grip, phase, seconds=2.):
        start = self.pose()[0].copy()
        for t in np.linspace(0, 1, round(seconds * 30)):
            s = t*t*(3-2*t)
            self.tick(self.ik(start*(1-s) + np.array(target)*s), grip, phase)
        for _ in range(15):
            self.tick(self.q, grip, phase + '_settle')

    def hold(self, grip, phase, seconds=1.):
        for _ in range(round(seconds*30)):
            self.tick(self.q, grip, phase)

    def transfer(self, color, destination):
        e = self.env
        p = e.block_positions()[color]
        block_rotation = e.data.xmat[e.id('body', 'block_' + color)].reshape(3, 3)
        self.yaw = float(np.arctan2(block_rotation[1, 0], block_rotation[0, 0]))
        self.move([*p[:2], .065], .95, color + '_approach')
        self.move([*p[:2], .011], .95, color + '_descend')
        for grip in np.linspace(.95, -.174, 45):
            self.tick(self.q, grip, color + '_close')
        self.hold(-.174, color + '_grasp_settle', .5)
        self.move([*p[:2], .075], -.174, color + '_lift')
        p = e.block_positions()[color]
        contacts, _ = self.contact_info()
        lifted = all(r['blocks'][color][2] > .045 and r['contacts'][color]['fixed'] and
                     r['contacts'][color]['moving'] and not r['contacts'][color]['support']
                     for r in self.trace[-15:])
        self.events.append(dict(color=color, stage='lift', success=bool(lifted), position=p.tolist(),
                                contacts=contacts[color]))
        print(self.events[-1], flush=True)
        if not lifted:
            raise RuntimeError(f'{color} failed bilateral-contact lift')
        # Expert reads simulated object position, like the existing Panda collector.
        offset = self.pose()[0] - p
        target = np.array(destination) + offset
        self.move([*target[:2], .075 + offset[2]], -.174, color + '_transport')
        self.move(target + [0, 0, .001], -.174, color + '_place', 2.5)
        for grip in np.linspace(-.174, .95, 45):
            self.tick(self.q, grip, color + '_open')
        self.move([*target[:2], .065], .95, color + '_retreat')

    def run(self, task):
        # Reset-only start posture: IK data never writes the rollout state afterwards.
        q = self.ik(np.array([.24, 0, .08]))
        self.env.set_pose(self.env.units.from_sim(np.r_[q, .95]))
        self.hold(.95, 'initial_settle')
        destination = [.27, 0 if task == 'stack' else -.05, .01]
        self.transfer('red', destination)
        if task == 'stack':
            base = self.env.block_positions()['red']
            self.transfer('yellow', [*base[:2], base[2]+.02])
        self.move([.21, .10, .065], .95, 'clear_target')
        self.hold(.95, 'stability_5s', 5)
        tail = self.trace[-150:]
        colors = ['red', 'yellow'] if task == 'stack' else ['red']
        tests = []
        for row in tail:
            pos = row['blocks']
            valid = all(row['upright'][c] > np.cos(np.deg2rad(10)) and
                        not row['contacts'][c]['robot'] and
                        row['contacts'][c]['support'] for c in colors)
            valid &= np.linalg.norm(np.array(pos['red'][:2])-destination[:2]) < .008
            valid &= abs(pos['red'][2]-.01) < .003
            if task == 'stack':
                valid &= np.linalg.norm(np.array(pos['yellow'][:2])-pos['red'][:2]) < .006
                valid &= abs(pos['yellow'][2]-pos['red'][2]-.02) < .003
                valid &= 'block_red_geom' in row['contacts']['yellow']['support_names']
            else:
                lo, hi = np.array(row['xy_bounds']['red'])
                valid &= bool(np.all(lo >= np.array(destination[:2])-.024) and
                              np.all(hi <= np.array(destination[:2])+.024))
            valid &= all(np.linalg.norm(np.array(row['tcp'])-pos[c]) > .08 for c in colors)
            tests.append(bool(valid))
        drift = max(float(np.max(np.linalg.norm(np.array([r['blocks'][c] for r in tail]) - tail[0]['blocks'][c], axis=1)))
                    for c in colors)
        return dict(success=all(tests) and drift < .002, stable_valid_frames=sum(tests),
                    stable_required_frames=150, drift_m=drift, destination=destination)

    def close(self):
        if self.writer:
            self.writer.close()
        self.env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--task', choices=['slot', 'stack'], required=True)
    parser.add_argument('--render', action='store_true')
    parser.add_argument('--config', type=Path)
    parser.add_argument('--layout-index', type=int, choices=[0, 1, 2], default=0)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text()) if args.config else recipe(args.layout_index)
    pilot = Pilot(cfg, args.output, args.render)
    result = dict(task=args.task, controller='scripted IK, not SmolVLA', success=False)
    try:
        result.update(pilot.run(args.task))
    except RuntimeError as error:
        result['error'] = str(error)
    finally:
        result['events'] = pilot.events
        result['sim_seconds'] = float(pilot.env.data.time)
        result['max_finger_penetration_m'] = max((r['max_finger_penetration_m'] for r in pilot.trace), default=0)
        result['final_positions'] = {c: p.tolist() for c, p in pilot.env.block_positions().items()}
        (args.output/'trace.json').write_text(json.dumps(pilot.trace))
        (args.output/'result.json').write_text(json.dumps(result, indent=2)+'\n')
        pilot.close()
    print(json.dumps(result, indent=2), flush=True)


if __name__ == '__main__':
    main()
