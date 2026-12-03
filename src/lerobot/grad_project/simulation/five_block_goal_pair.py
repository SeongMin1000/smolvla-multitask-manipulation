"""Five movable blocks sharing a single slot/stack scene; no policy or generator."""

import json
import copy
from pathlib import Path

import numpy as np
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.models.grippers import GRIPPER_MAPPING, PandaGripper
from robosuite.utils.mjcf_utils import new_site

from lerobot.grad_project.paths import lerobot_root
from lerobot.grad_project.simulation.block_angles import sample_yaw

DEFAULT_CONFIG = lerobot_root() / "project/config/simulation/five_block_goal_pair.json"
CAMERAS = ("agentview", "robot0_eye_in_hand", "topview")


class Panda600HzGripper(PandaGripper):
    """Same opening speed per second as PandaGripper at the old500Hz physics rate."""

    @property
    def speed(self):
        return super().speed * 500 / 600


GRIPPER_MAPPING['Panda600HzGripper'] = Panda600HzGripper


def load_config(path=DEFAULT_CONFIG):
    cfg = copy.deepcopy(path) if isinstance(path, dict) else json.loads(Path(path).read_text())
    count = len(cfg["order"])
    assert len(set(cfg["order"])) == count
    assert count == 5 or (count == 3 and cfg.get("spawn_mode") == "anchored")
    slots = np.array(cfg["slot_offsets"])
    assert slots.shape == (count, 2)
    assert np.all(np.abs(slots) + np.array(cfg["slot_size"]) / 2 <= np.array(cfg["target_inner_size"]) / 2)
    for i in range(count):
        for j in range(i):
            assert np.any(np.abs(slots[i] - slots[j]) > np.array(cfg["block_size"])[:2])
    return cfg


class FiveBlockGoalPair(SingleArmEnv):
    def initialize_time(self, control_freq):
        super().initialize_time(control_freq)
        if self.cfg.get('control_hz', 20) == 30:
            # Robosuite truncates the substep count.500Hz/30Hz would execute only
            # 16steps (32ms).600Hz gives exactly20substeps per33.333ms action.
            self.model_timestep = 1 / 600
            self.sim.model.opt.timestep = self.model_timestep
            if int(self.control_timestep / self.model_timestep) != 20:
                raise RuntimeError('Nonintegral30Hz physics schedule')

    def __init__(self, task="slot", layout_seed=0, config_path=DEFAULT_CONFIG,
                 start_zone=None, target_block=None, **kwargs):
        self.cfg = load_config(config_path)
        if task not in self.cfg["prompts"]:
            raise ValueError(task)
        self.task_name = task
        self.layout_seed = int(layout_seed)
        self.order = list(self.cfg["order"])
        self.episode_plan = None
        self.prompt = self.cfg["prompts"][task]
        self.half = np.array(self.cfg["block_size"]) / 2
        self.center = np.array(self.cfg["target_center"])
        self.slots = self.center + np.array(self.cfg["slot_offsets"])
        self.slot_by_color = dict(zip(self.cfg["order"], self.slots, strict=True))
        self.start_zone = start_zone
        self.target_block = target_block
        if self.cfg.get('spawn_mode', 'continuous') not in ('continuous', 'grid', 'anchored'):
            raise ValueError('spawn_mode must be continuous, grid or anchored')
        self.grid_enabled = self.cfg.get('spawn_mode', 'continuous') == 'grid'
        if start_zone is not None and not self.grid_enabled:
            raise ValueError('start_zone requires grid mode')
        self.distractor_count = int(self.cfg.get('distractor_count', 0))
        if self.distractor_count < 0 or (self.distractor_count and not self.grid_enabled):
            raise ValueError('Distractors require grid mode and a nonnegative count')
        super().__init__(**kwargs)

    def _load_model(self):
        super()._load_model()
        self.robots[0].robot_model.set_base_xpos(
            self.robots[0].robot_model.base_xpos_offset["table"](self.cfg["table_size"][0]))
        arena = TableArena(table_full_size=self.cfg["table_size"],
                           table_offset=[0, 0, self.cfg["table_z"]])
        arena.set_origin([0, 0, 0])

        def outline(name, xy, half, width, rgba):
            for axis in (0, 1):
                for side in (-1, 1):
                    pos = np.r_[xy, self.cfg["table_z"] + 0.001]
                    pos[axis] += side * (half[axis] + width / 2)
                    size = np.r_[np.array(half) + width, .0004]
                    size[axis] = width / 2
                    arena.worldbody.append(new_site(name=f"{name}_{axis}_{side}", pos=pos,
                                                    size=size, rgba=rgba, type="box", group="1"))

        outline("target", self.center, np.array(self.cfg["target_inner_size"]) / 2,
                self.cfg["target_border_width"], [0.025, 0.025, 0.025, 1])
        if self.cfg.get("show_slot_markers", True):
            for name, xy in zip(self.order, self.slots, strict=True):
                outline(f"slot_{name}", xy, np.array(self.cfg["slot_size"]) / 2,
                        .0008, self.cfg["colors"][name])
        # The centre mark has no collision or reward shaping.
        if self.cfg.get("show_stack_marker", True):
            arena.worldbody.append(new_site(name="stack_center", pos=np.r_[self.center, self.cfg["table_z"] + .0012],
                                            size=[.003], rgba=[.15, .15, .15, 1], type="sphere", group="1"))
        arena.set_camera(camera_name="topview", pos=[0, 0, 1.75],
                         quat=[.70710678, 0, 0, .70710678])
        if self.grid_enabled:
            from lerobot.grad_project.simulation.grid_zone_overlay import add_overlay_assets
            add_overlay_assets(arena, self.cfg)
        self.blocks = {name: BoxObject(name, size=self.half, rgba=self.cfg["colors"][name])
                       for name in self.order}
        self.distractors = {f'distractor_{i}': BoxObject(f'distractor_{i}', size=self.half,
                            rgba=[.45, .45, .45, 1]) for i in range(self.distractor_count)}
        self.model = ManipulationTask(arena, [self.robots[0].robot_model],
                                      list(self.blocks.values()) + list(self.distractors.values()))

    def _setup_references(self):
        super()._setup_references()
        self.body_ids = {n: self.sim.model.body_name2id(obj.root_body) for n, obj in self.blocks.items()}

    def _reset_internal(self):
        super()._reset_internal()
        if self.deterministic_reset:
            return
        if self.cfg.get('spawn_mode') == 'anchored':
            for name in self.order:
                pose = self.cfg['spawn_poses'][name]
                yaw = pose['yaw']
                self.sim.data.set_joint_qpos(self.blocks[name].joints[0],
                    np.r_[pose['xy'], self.cfg['table_z'] + self.half[2] + .001,
                          np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            return
        if self.grid_enabled:
            from lerobot.grad_project.simulation.grid_zones import build_grid, sample_layout, fixed_grid
            if not hasattr(self, 'zones'):
                self.zones, self.zone_report = (fixed_grid(self, self.cfg['fixed_grid_file'])
                    if self.cfg.get('fixed_grid_file') else build_grid(self))
            self.spawn_layout = (copy.deepcopy(self.episode_plan['layout']) if self.episode_plan is not None
                else sample_layout(self.cfg, self.zones, self.layout_seed,
                    self.start_zone, self.target_block, self.distractor_count))
            objects = {**self.blocks, **self.distractors}
            for name, record in self.spawn_layout.items():
                yaw = record['yaw']
                self.sim.data.set_joint_qpos(objects[name].joints[0],
                    np.r_[record['xy'], self.cfg['table_z'] + self.half[2] + .001,
                          np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])
            self.set_zone_overlay(self.cfg.get('show_zone_overlay', False))
            return
        rng = np.random.default_rng(self.layout_seed)
        positions = []
        low, high = np.array(self.cfg["spawn_bounds"])
        exclusion = np.array(self.cfg["target_inner_size"]) / 2 + self.cfg["spawn_goal_clearance"]
        for name in self.order:
            for _ in range(10000):
                xy = rng.uniform(low, high)
                if np.all(np.abs(xy - self.center) < exclusion):
                    continue
                if any(np.linalg.norm(xy - p) < self.cfg["spawn_min_center_distance"] for p in positions):
                    continue
                break
            else:
                raise RuntimeError("Could not sample separated blocks within the configured workspace")
            positions.append(xy)
            yaw = sample_yaw(self.cfg, rng)
            self.sim.data.set_joint_qpos(self.blocks[name].joints[0],
                np.r_[xy, self.cfg["table_z"] + self.half[2] + .001,
                      np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)])

    def set_zone_overlay(self, show):
        """Live visual toggle; never alters qpos, contacts or goal predicates."""
        from lerobot.grad_project.simulation.grid_zone_overlay import set_overlay
        set_overlay(self, show)

    def geometry(self):
        xyz = np.array([self.sim.data.body_xpos[self.body_ids[n]] for n in self.order])
        rotations = np.array([self.sim.data.body_xmat[self.body_ids[n]].reshape(3, 3) for n in self.order])
        extents = np.abs(rotations) @ self.half
        flat = rotations[:, 2, 2] > np.cos(np.deg2rad(10))
        released = np.array([not self.check_contact(self.robots[0].gripper, self.blocks[n]) for n in self.order])
        table = np.array([self.check_contact(self.blocks[n], "table_collision") for n in self.order])
        destinations = np.array([self.slot_by_color[name] for name in self.order])
        contained = np.all(np.abs(xyz[:, :2] - destinations) + extents[:, :2]
                           <= np.array(self.cfg["slot_size"]) / 2, axis=1)
        slot_each = contained & flat & released & table
        # Assigned slots are disjoint; full containment guarantees no block overlap.
        base = (np.linalg.norm(xyz[0, :2] - self.center) < .008 and table[0])
        stack_each = [bool(base and flat[0] and released[0])]
        for i in range(1, len(self.order)):
            contact = self.check_contact(self.blocks[self.order[i]], self.blocks[self.order[i - 1]])
            aligned = np.linalg.norm(xyz[i, :2] - xyz[i - 1, :2]) < .006
            height = abs(xyz[i, 2] - xyz[i - 1, 2] - 2 * self.half[2]) < .004
            stack_each.append(bool(contact and aligned and height and flat[i] and released[i]))
        return dict(positions=dict(zip(self.order, xyz.tolist(), strict=True)),
                    slot_each=slot_each.tolist(), stack_each=stack_each,
                    slot=bool(np.all(slot_each)), stack=bool(all(stack_each)))

    def _check_success(self):
        # Instantaneous geometry only. Future rollout evaluation must also require
        # sustained stability and verify temporal placement order.
        return self.geometry()[self.task_name]

    def reward(self, action=None):
        return float(self._check_success())

    def set_episode_plan(self, plan):
        """Stage an audited CSV plan for the next reset; never teleport mid-episode."""
        from lerobot.grad_project.simulation.scenario_layout import validate_layout
        if not self.grid_enabled or self.distractor_count:
            raise ValueError('Scenario collection requires grid mode with five task blocks only')
        if sorted(plan['order']) != sorted(self.cfg['order']):
            raise ValueError('Plan must contain all five colors once')
        if self.cfg.get('scenario_order_mode') == 'fixed' and plan['order'] != self.cfg['order']:
            raise ValueError('Current scene requires fixed red/yellow/wood/green/blue order')
        validate_layout(self.cfg, self.zones, plan['layout'])
        self.episode_plan = copy.deepcopy(plan)
        self.order = list(plan['order'])
        self.prompt = plan['prompt']


def make_env(task="slot", seed=0, image_size=512, render=True, config_path=DEFAULT_CONFIG,
             cameras=CAMERAS, start_zone=None, target_block=None):
    from robosuite.controllers import load_controller_config
    cfg = load_config(config_path)
    hz = cfg.get('control_hz', 20)
    if hz not in (20, 30):
        raise ValueError('Supported control_hz values are20and30')
    return FiveBlockGoalPair(task=task, layout_seed=seed, config_path=cfg,
        start_zone=start_zone, target_block=target_block,
        robots="Panda", initialization_noise=None,
        gripper_types='Panda600HzGripper' if hz == 30 else 'default',
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        has_renderer=False, has_offscreen_renderer=render, use_camera_obs=render,
        camera_names=list(cameras), camera_heights=image_size, camera_widths=image_size,
        control_freq=hz, horizon=120*hz, ignore_done=True, hard_reset=False)
