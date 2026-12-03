"""Single-block paired language tasks with the existing Panda OSC and camera mounts.

The external (agentview) image's horizontal axis is world +Y. Distances are metres.
"""
from dataclasses import dataclass

import numpy as np
from robosuite.controllers import load_controller_config
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_site

from lerobot.grad_project.simulation.collect_custom_goal_pair import control
from lerobot.grad_project.simulation.five_block_goal_pair import DEFAULT_CONFIG, load_config

SLOTS = ("left", "center", "right")
PROMPTS = {slot: f"Put the block into the {slot} slot" for slot in SLOTS}
CAMERAS = ("agentview", "robot0_eye_in_hand")
HZ = 20
CELL = .08  # centre-to-centre pitch
LINE = .005
HOME_POSITION_TOL = .015
HOME_ANGLE_TOL = np.deg2rad(5)
SEEDS = {"train": 314159, "eval": 271828}


@dataclass(frozen=True)
class Layout:
    center: tuple
    spawn: tuple


def layouts(split, count, offset=0):
    """Sample without replacement on a 1-mm lattice; splits have disjoint coordinates.

    Randomly permute the whole square once, then give each split a disjoint half.
    Task identity never enters placement sampling. Layout IDs survive batching.
    """
    codes = np.random.default_rng(104729).permutation(201**2)
    pool = codes[0::2] if split == "train" else codes[1::2]
    if split not in SEEDS or count < 1 or offset < 0 or offset + count > len(pool):
        raise ValueError("Invalid split or requested layout range")
    for i in range(offset, offset + count):
        a, b = divmod(int(pool[i]), 201)
        center = np.array([-.10, 0.]) + (np.array([a, b]) - 100) / 1000
        rng = np.random.default_rng([SEEDS[split], i])
        angle = rng.uniform(0, 2*np.pi)
        spawn = np.array([.115, 0.]) + .02*np.sqrt(rng.random())*np.array([np.cos(angle), np.sin(angle)])
        yield i, Layout(tuple(map(float, center)), tuple(map(float, spawn)))


class ThreeSlots(SingleArmEnv):
    def __init__(self, layout, image_size=512, render=True):
        self.cfg = load_config(DEFAULT_CONFIG)
        self.layout = layout
        self.center = np.asarray(layout.center)
        self.targets = self.center + np.array([[0., -CELL], [0., 0.], [0., CELL]])
        self.half = np.array(self.cfg["block_size"])/2
        self.board = self.cfg["table_z"]
        extent = np.array([CELL/2, 1.5*CELL]) + LINE/2
        if (np.any(np.abs(self.center) + extent > np.array(self.cfg["table_size"][:2])/2)
                or np.all(np.abs(np.array(layout.spawn) - self.center) <= extent + self.half[:2])):
            raise ValueError("Goal outside table or block overlaps target")
        self.image_size = image_size
        super().__init__(robots="Panda", initialization_noise=None,
                         controller_configs=load_controller_config(default_controller="OSC_POSE"),
                         has_renderer=False, has_offscreen_renderer=render, use_camera_obs=False,
                         control_freq=HZ, horizon=120*HZ, ignore_done=True, hard_reset=False)

    def _load_model(self):
        super()._load_model()
        robot = self.robots[0].robot_model
        robot.set_base_xpos(robot.base_xpos_offset["table"](self.cfg["table_size"][0]))
        arena = TableArena(table_full_size=self.cfg["table_size"], table_offset=[0, 0, self.board])
        arena.set_origin([0, 0, 0])
        arena.set_camera(camera_name="topview", pos=[0, 0, 1.75], quat=[.70710678, 0, 0, .70710678])
        for axis, edges in [(0, (-.5, .5)), (1, (-1.5, -.5, .5, 1.5))]:
            for j, edge in enumerate(edges):
                pos = np.r_[self.center, self.board + .001]
                pos[axis] += edge * CELL
                size = [CELL/2 + LINE/2, 1.5*CELL + LINE/2, .0004]
                size[axis] = LINE/2
                arena.worldbody.append(new_site(name=f"border_{axis}_{j}", type="box", group="1",
                                                pos=pos, size=size, rgba=[.025, .025, .025, 1]))
        self.block = BoxObject("red", size=self.half, rgba=self.cfg["colors"]["red"])
        self.model = ManipulationTask(arena, [robot], [self.block])

    def _setup_references(self):
        super()._setup_references()
        self.body = self.sim.model.body_name2id(self.block.root_body)

    def _reset_internal(self):
        super()._reset_internal()
        self.sim.data.set_joint_qpos(self.block.joints[0], np.r_[self.layout.spawn,
                                    self.board+self.half[2]+.001, 1., 0., 0., 0.])

    def start(self):
        self.reset()
        # Settle physics before recording frame zero, identically for all prompts.
        for _ in range(15):
            obs, *_ = self.step(np.array([0., 0., 0., 0., 0., 0., -1.]))
        self.home = obs["robot0_eef_pos"].copy()
        self.rotation = self.sim.data.site_xmat[self.robots[0].eef_site_id].reshape(3,3).copy()
        return obs

    def reward(self, action=None):
        return 0.  # One shared scene. Episode scoring is prompt-specific in RolloutLog.

    def images(self):
        return [self.sim.render(width=self.image_size, height=self.image_size, camera_name=c)[::-1].copy()
                for c in CAMERAS]

    def position(self):
        return self.sim.data.body_xpos[self.body].copy()


def segment(start, end, steps, entry=None, exit_velocity=None):
    """Cubic Hermite path; tangents are expressed in metres per control step."""
    a, b = np.asarray(start), np.asarray(end)
    u = np.arange(1, steps + 1)[:, None] / steps
    v0 = np.zeros(3) if entry is None else np.asarray(entry)*steps
    v1 = np.zeros(3) if exit_velocity is None else np.asarray(exit_velocity)*steps
    return a + (3*u**2-2*u**3)*(b-a) + (u**3-2*u**2+u)*v0 + (u**3-u**2)*v1


def expert(env, slot):
    """Generate normalized OSC actions causally, correcting tracking via the controller."""
    source = env.position()
    approach = source + [0, 0, .08]
    grasp = source + [0, 0, .005]
    r = env.rotation

    def follow(phase, points, grip):
        for point in points:
            yield phase, control(env, point, r, grip)

    yield from follow("approach", segment(env.home, approach, 34), -1.)
    yield from follow("descend_grasp", segment(approach, grasp, 27), -1.)
    # Fingers are moving here. End as soon as both pads grip, no fixed dwell.
    for _ in range(12):
        yield "close", control(env, grasp, r, 1.)
        if env._check_grasp(env.robots[0].gripper, env.block):
            break
    offset = env.robots[0].controller.ee_pos.copy() - env.position()
    lift = env.position() + [0, 0, .038]
    hover = np.r_[env.center, env.board + .12]
    dest = np.r_[env.targets[SLOTS.index(slot)], env.board + env.half[2]+.0006]
    down = [0, 0, -.0012]
    for phase, points in (
        ("lift", segment(env.position(), lift, 20, exit_velocity=[0,0,.001])),
        ("transport", segment(lift, hover + [0,0,.035], 92, entry=[0,0,.001], exit_velocity=down)),
        ("transport", segment(hover + [0,0,.035], hover, 30, entry=down, exit_velocity=down)),
        ("branch", segment(hover, dest, 42, entry=down)),
    ):
        yield from follow(phase, points + offset, 1.)
    # Open while rising gently, then retreat; release does not insert a waiting phase.
    start = dest + offset
    above = start + [0, 0, .07]
    yield from follow("release_rise", segment(start, above, 28, exit_velocity=[0,0,.001]), -1.)
    yield from follow("return", segment(above, env.home, 78, entry=[0,0,.001]), -1.)


class RolloutLog:
    def __init__(self, env, slot):
        self.env, self.slot = env, slot
        self.lifted = False
        self.stable = 0
        self.last_cell = None
        self.last_position = env.position()
        self.steps = 0

    def update(self):
        env = self.env
        pos = env.position()
        rot = env.sim.data.body_xmat[env.body].reshape(3, 3)
        self.lifted |= bool(pos[2] > env.board + env.half[2]+.02 and env._check_grasp(env.robots[0].gripper, env.block))
        extents = (np.abs(rot) @ env.half)[:2]
        fits = np.all(np.abs(pos[:2]-env.targets) + extents <= (CELL-LINE)/2, axis=1)
        supported = env.check_contact(env.block, "table_collision")
        released = not env.check_contact(env.robots[0].gripper, env.block)
        self.released = bool(released and supported)
        cell = next((s for s, ok in zip(SLOTS, fits, strict=True) if ok), None)
        steady = np.linalg.norm(pos-self.last_position) < .001 and rot[2,2] > np.cos(np.deg2rad(10))
        if self.released and steady and cell is not None:
            self.stable = self.stable + 1 if cell == self.last_cell else 1
        else:
            self.stable = 0
        self.last_position, self.last_cell = pos, cell
        self.steps += 1

    def result(self):
        env = self.env
        hand = env.robots[0].eef_site_id
        home_distance = np.linalg.norm(env.sim.data.site_xpos[hand]-env.home)
        orient = env.sim.data.site_xmat[hand].reshape(3,3) @ env.rotation.T
        home_angle = np.arccos(np.clip((np.trace(orient)-1)/2, -1., 1.))
        home = bool(home_distance <= HOME_POSITION_TOL and home_angle <= HOME_ANGLE_TOL)
        target = env.targets[SLOTS.index(self.slot)]
        delta = self.last_position - np.r_[target, env.board+env.half[2]]
        actual = self.last_cell if self.stable >= 10 else None
        placed = self.lifted and actual == self.slot
        success = placed and home
        if success:
            failure = None
        elif not self.lifted:
            failure = "grasp_failed"
        elif placed:
            failure = "return_failed"
        elif actual:
            failure = ("wrong_adjacent_slot" if abs(SLOTS.index(actual)-SLOTS.index(self.slot)) == 1
                       else "wrong_nonadjacent_slot")
        elif not self.released:
            failure = "not_released_or_unsupported"
        elif self.last_cell:
            failure = "unstable_placement"
        else:
            failure = "outside_or_crosses_border"
        return dict(task=self.slot, prompt=PROMPTS[self.slot], steps=self.steps, lifted=self.lifted,
                    placed=placed, returned=home, success=success, failure=failure,
                    actual_slot=actual, final_xyz=self.last_position.tolist(),
                    target_xy=target.tolist(), distance_mm=float(1000*np.linalg.norm(delta)),
                    xy_error_mm=float(1000*np.linalg.norm(delta[:2])), lateral_mm=float(1000*delta[1]),
                    home_error_mm=float(1000*home_distance), home_angle_deg=float(np.rad2deg(home_angle)))
