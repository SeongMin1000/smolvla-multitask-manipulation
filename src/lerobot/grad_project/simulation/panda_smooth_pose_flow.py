"""Independent Panda 46-zone motion pilot; does not replace existing datasets.

All motion uses the existing OSC controller and contact physics. Object poses
are read for the scripted expert, never assigned after reset. Videos are expert
demonstrations, not learned-policy rollouts.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation, Slerp

from lerobot.grad_project.simulation.collect_custom_goal_pair import control
from lerobot.grad_project.simulation.collect_five_block_demos import (
    CAMERAS, Collector, DemoFailure, write_page,
)
from lerobot.grad_project.simulation.five_block_goal_pair import DEFAULT_CONFIG, make_env
from lerobot.grad_project.simulation.block_angles import nearest_square_turn

DISCRETE_CONFIG = DEFAULT_CONFIG.with_name('five_block_goal_pair_discrete_yaw.json')


class SmoothCollector(Collector):
    def __init__(self, *args, orientation_mode='adaptive', **kwargs):
        super().__init__(*args, **kwargs)
        if orientation_mode not in ('block', 'home', 'adaptive'):
            raise ValueError(orientation_mode)
        self.orientation_mode = orientation_mode
        self.approach_contacts = []
        self.motion_samples = []
        self.other_contacts = []

    def steps20(self, count):
        """Keep the duration of a legacy20Hz hold/timeout at the active frequency."""
        return max(1, round(count * self.fps / 20))

    def hold(self, phase, target, rotation, grip, steps):
        return super().hold(phase, target, rotation, grip, self.steps20(steps))

    def move(self, phase, target, rotation, grip, max_steps=110, min_steps=12, tolerance=.0025):
        return super().move(phase, target, rotation, grip, self.steps20(max_steps),
                            self.steps20(min_steps), tolerance)

    def step(self, action):
        super().step(action)
        # Pilot saves MP4 + physics traces, not another copy of the RGB dataset.
        for frames in self.images.values():
            frames.clear()
        if self.phase == 'descend_grasp':
            for name in self.env.order:
                if self.env.check_contact(self.env.robots[0].gripper, self.env.blocks[name]):
                    self.approach_contacts.append(dict(frame=len(self.arrays['action']), color=name))
        if self.phase in ('small_lift', 'transport', 'descend_place'):
            self.motion_samples.append(dict(phase=self.phase, color=self.color,
                xyz=self.pos(self.color).tolist(), rotation=self.rot(self.color).tolist()))
        if self.phase in ('transport', 'descend_place', 'release', 'retreat', 'return_observe'):
            for name in self.env.order:
                if name != self.color and (self.env.check_contact(self.env.robots[0].gripper, self.env.blocks[name])
                        or self.env.check_contact(self.env.blocks[self.color], self.env.blocks[name])):
                    self.other_contacts.append(dict(frame=len(self.arrays['action']), phase=self.phase,
                                                    held=self.color, touched=name))

    def path(self, phase, target, rotation, grip, seconds, *, held=None, peak=None):
        """Quintic timing, parabolic block path, orientation-aware in-hand offset."""
        self.phase = phase
        c = self.env.robots[0].controller
        r0 = c.ee_ori_mat.copy()
        offset = r0.T @ (self.pos(held) - c.ee_pos) if held else np.zeros(3)
        start = self.pos(held) if held else c.ee_pos.copy()
        target = np.asarray(target, dtype=float)
        slerp = Slerp([0, 1], Rotation.from_matrix(np.stack([r0, rotation])))
        bump = 0.
        if peak is not None:
            peak = max(peak, start[2], target[2])
            a = peak - (start[2] + target[2]) / 2
            dz = target[2] - start[2]
            bump = (a + np.sqrt(max(0., a*a - dz*dz/4))) / 2
        for t in np.linspace(0, 1, round(seconds * self.fps) + 1)[1:]:
            s = t**3 * (10 - 15*t + 6*t*t)
            r = slerp(s).as_matrix()
            point = start * (1-s) + target*s
            point[2] += 4*bump*s*(1-s)
            self.step(control(self.env, point - r @ offset, r, grip))
        self.move(phase, target - rotation @ offset, rotation, grip, min_steps=5)

    def run(self, block_limit=None):
        z = self.env.cfg['table_z']
        if self.task == 'stack':
            hover_height = float(self.env.cfg.get('stack_hover_block_center_height_m', .15))
            if not np.isfinite(hover_height) or hover_height - self.env.half[2] <= len(self.env.order)*2*self.env.half[2]:
                raise ValueError('Fixed hover must clear the complete five-block tower')
            stack_hover = np.r_[self.env.center, z + hover_height]
        for _ in range(self.steps20(20)):
            self.step(np.array([0, 0, 0, 0, 0, 0, -1.], dtype=np.float32))
        home = self.obs['robot0_eef_pos'].copy()
        home_r = self.env.robots[0].controller.ee_ori_mat.copy()
        self.events.append(dict(event='observe_pose', xyz=home.tolist(), rotation=home_r.tolist()))
        for index, name in enumerate(self.env.order):
            self.color = name
            source = self.pos(name)
            rotation = home_r if self.orientation_mode in ('home', 'adaptive') else self.grasp_rotation(name)
            above = np.r_[source[:2], z+.10]
            self.path('approach', above, rotation, -1., 2.5)
            if self.orientation_mode == 'adaptive':
                block_yaw = np.arctan2(self.rot(name)[1, 0], self.rot(name)[0, 0])
                home_yaw = np.arctan2(home_r[1, 0], home_r[0, 0])
                turn = nearest_square_turn(block_yaw-home_yaw)
                rotation = Rotation.from_euler('z', turn).as_matrix() @ home_r
                self.events.append(dict(event='align_grasp', color=name,
                    block_yaw_degrees=float(np.rad2deg(block_yaw)), turn_degrees=float(np.rad2deg(turn))))
                self.path('align_grasp', above, rotation, -1., .8)
            grasp = source + [0, 0, .005]
            self.path('descend_grasp', grasp, rotation, -1., 1.5)
            self.hold('close', grasp, rotation, 1., 25)
            self.path('small_lift', self.pos(name)+[0, 0, .015], rotation, 1., .8, held=name)
            if self.pos(name)[2] < source[2]+.010 or not self.env._check_grasp(
                    self.env.robots[0].gripper, self.env.blocks[name]):
                raise DemoFailure('grasp_or_small_lift_failed')
            self.events.append(dict(color=name, event='lift', frame=len(self.arrays['action'])))
            if index == 0:
                self.prefix_end = len(self.arrays['action'])
            place_r = (home_r if self.orientation_mode == 'home' else
                       self.placement_rotation(name, self.env.robots[0].controller.ee_ori_mat))
            if self.orientation_mode == 'adaptive':
                # All four square-equivalent placements fit the slot. Choose the
                # gripper pose nearest observe, avoiding a90deg jump at the45deg tie.
                br = self.rot(name)
                choices = [Rotation.from_euler('z', k*np.pi/2).as_matrix() @ br.T @
                           self.env.robots[0].controller.ee_ori_mat for k in range(4)]
                place_r = min(choices, key=lambda r: Rotation.from_matrix(r @ home_r.T).magnitude())
            if self.task == 'slot':
                destination = np.r_[self.env.slot_by_color[name], z+self.env.half[2]]
                # Three-block peak, then a short vertical descent above the slot.
                self.path('transport', destination+[0, 0, .035], place_r, 1., 3.5,
                          held=name, peak=z+.06)
            else:
                # All colours visit the SAME world-space block-centre waypoint.
                # Only release Z follows the actual tower height. Fixed XY keeps
                # the commanded descent vertical rather than following XY drift.
                release_z = (z+self.env.half[2] if index == 0 else
                             self.pos(self.env.order[index-1])[2]+2*self.env.half[2])
                destination = np.r_[self.env.center, release_z]
                self.path('transport', stack_hover, place_r, 1., 3.5, held=name)
                self.events.append(dict(event='stack_hover', color=name,
                    frame=len(self.arrays['action']), target_block_xyz=stack_hover.tolist(),
                    actual_block_xyz=self.pos(name).tolist(), release_block_xyz=destination.tolist()))
            self.path('descend_place', destination+[0, 0, .001], place_r, 1., 1.5, held=name)
            place = self.env.robots[0].controller.ee_pos.copy()
            if self.orientation_mode in ('home', 'adaptive'):
                # Panda increments its target from sign(action); zero holds it.
                # Target about24mm per finger, rather than fully opening to40mm
                # beside occupied slots. No direct actuator or object-state write.
                self.phase = 'release'
                for _ in range(self.steps20(22)):
                    grip = -1. if self.env.robots[0].gripper.current_action[0] < .2-1e-8 else 0.
                    self.step(control(self.env, place, place_r, grip))
            else:
                self.hold('release', place, place_r, -1., 22)
            retreat = place + [0, 0, .08]
            self.path('retreat', retreat, place_r, -1. if self.orientation_mode == 'block' else 0., 1.)
            self.path('return_observe', home, home_r, -1., 2.5)
            self.hold('placement_check', home, home_r, -1., 12)
            if not all(self.env.geometry()[self.task+'_each'][:index+1]):
                raise DemoFailure(f'placement_failed_{self.env.geometry()[self.task+"_each"]}')
            self.events.append(dict(color=name, event='placed_and_returned', frame=len(self.arrays['action'])))
            print(f'{self.name}: placed and returned {name}', flush=True)
            if block_limit and index+1 >= block_limit:
                return dict(probe_blocks=index+1)
        self.hold('task_complete', home, home_r, 1., 20)
        self.train_end = len(self.arrays['action'])
        self.hold('stability_check', home, home_r, 1., 100)
        tail = self.arrays['geometry'][-self.steps20(100):]
        positions = np.array([[g['positions'][n] for n in self.env.order] for g in tail])
        drift = np.max(np.linalg.norm(positions-positions[0], axis=2))
        if not all(g[self.task] for g in tail) or drift > .002:
            raise DemoFailure('final_5s_stability_failed')
        retreat = min(np.linalg.norm(np.asarray(g['eef_xyz']) - np.asarray(p))
                      for g in tail for p in g['positions'].values())
        if retreat < .10:
            raise DemoFailure('insufficient_final_retreat')
        return dict(stable_seconds=5, max_block_motion_mm=float(drift*1000),
                    min_final_retreat_mm=float(retreat*1000))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    p.add_argument('--tasks', nargs='+', choices=['slot', 'stack'], default=['slot', 'stack'])
    p.add_argument('--physics-only', action='store_true')
    p.add_argument('--image-size', type=int, default=256)
    p.add_argument('--start-zones', nargs='+', default=[None])
    p.add_argument('--block-limit', type=int)
    p.add_argument('--config', type=Path, default=DISCRETE_CONFIG)
    p.add_argument('--spawn-yaw-degrees', type=float, choices=[0, 20, 45, 75],
                   help='Force all five blocks to one allowed angle for controlled tests')
    p.add_argument('--orientation-mode', choices=['block', 'home', 'adaptive'], default='adaptive',
                   help='adaptive aligns the nearest square face above the block; home keeps observe orientation')
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    cfg = json.loads(args.config.read_text())
    if args.spawn_yaw_degrees is not None:
        cfg['yaw_choices_degrees'] = [args.spawn_yaw_degrees]
    (args.output/'scene_config.json').write_text(json.dumps(cfg, indent=2))
    (args.output/'source.py').write_text(Path(__file__).read_text())
    records = []
    for zone in args.start_zones:
        for seed in args.seeds:
            for task in args.tasks:
                name = f'{task}_{seed:03d}_{zone or "random"}'
                env = make_env(task, seed, args.image_size, not args.physics_only,
                               config_path=cfg, cameras=CAMERAS, start_zone=zone)
                c = None
                try:
                    c = SmoothCollector(env, task, seed, args.output, not args.physics_only, name=name,
                                        orientation_mode=args.orientation_mode)
                    success, failure, detail = False, None, {}
                    try:
                        detail = c.run(args.block_limit)
                        success = True
                    except DemoFailure as e:
                        failure = str(e)
                    record = dict(name=name, task=task, seed=seed, success=success, failure=failure,
                        orientation_mode=args.orientation_mode,
                        detail=detail, events=c.events, spawn_layout=env.spawn_layout,
                        frames=len(c.arrays['action']), final=env.geometry(),
                        approach_contacts=c.approach_contacts, motion_samples=c.motion_samples,
                        other_contacts=c.other_contacts,
                        initial_state_hash=c.initial_hash,
                        source_sha256=hashlib.sha256((args.output/'source.py').read_bytes()).hexdigest(),
                        video=f'{name}.mp4' if not args.physics_only else None)
                    np.savez_compressed(args.output/f'{name}.npz', **{
                        k: np.asarray(c.arrays[k]) for k in ('action','state','physics','phase','color')})
                    (args.output/f'{name}.json').write_text(json.dumps(record, indent=2))
                    records.append(record)
                    (args.output/'summary.json').write_text(json.dumps(records, indent=2))
                    (args.output/'grid_report.json').write_text(json.dumps(env.zone_report, indent=2))
                    write_page(args.output, records)
                    print(json.dumps(dict(name=name, success=success, failure=failure)), flush=True)
                finally:
                    if c and c.writer:
                        c.writer.close()
                    env.close()
    (args.output/'COMPLETE').write_text('See summary.json; pilot only, not training data.\n')


if __name__ == '__main__':
    main()
