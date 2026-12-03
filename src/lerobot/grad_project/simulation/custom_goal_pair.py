"""Paired slot/stack scene on robosuite, the simulation backend used by MimicGen.

This is a custom pilot, not a published MimicGen benchmark. Ground-truth geometry
is available to the demonstration generator and evaluator only, not policy inputs.
"""

import numpy as np
from robosuite.environments.manipulation.single_arm_env import SingleArmEnv
from robosuite.environments.manipulation.stack import Stack
from robosuite.models.arenas import TableArena
from robosuite.models.objects import BoxObject
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.mjcf_utils import new_site

PROMPTS = {
    "slot": "put the red block in the red outlined slot",
    "stack": "stack the red block on the green block",
}
CAMERAS = ("agentview", "robot0_eye_in_hand")


class CustomGoalPair(Stack):
    # Provisional Panda workspace coordinates (metres); not SO-101 calibration.
    slot_xy = np.array([0.08, -0.065])
    stack_xy = np.array([0.08, 0.0])
    red_half = np.array([0.02, 0.02, 0.01])
    green_half = np.array([0.025, 0.025, 0.01])
    slot_half = np.array([0.03, 0.03])

    def __init__(self, task="slot", layout_seed=0, **kwargs):
        if task not in PROMPTS:
            raise ValueError(task)
        self.task_name = task
        self.layout_seed = int(layout_seed)
        super().__init__(**kwargs)

    def _load_model(self):
        SingleArmEnv._load_model(self)
        self.robots[0].robot_model.set_base_xpos(
            self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        )
        arena = TableArena(table_full_size=self.table_full_size,
                           table_friction=self.table_friction, table_offset=self.table_offset)
        arena.set_origin([0, 0, 0])

        def outline(name, xy, half, color):
            # Sites are visual only: no hidden walls or collision-assisted placement.
            for axis in (0, 1):
                for side in (-1, 1):
                    pos = np.array([*xy, self.table_offset[2] + 0.001])
                    pos[axis] += side * half[axis]
                    size = np.array([*half, 0.0004])
                    size[axis] = 0.0015
                    arena.worldbody.append(new_site(
                        name=f"{name}_{axis}_{side}", pos=pos, size=size,
                        rgba=color, type="box", group="1"))

        # 20 cm along y, 10 cm along x. Both task goals visible under both prompts.
        outline("target", [0.08, 0], [0.05, 0.10], [0.05, 0.05, 0.05, 1])
        outline("slot", self.slot_xy, self.slot_half, [0.8, 0.05, 0.05, 1])
        self.cubeA = BoxObject("cubeA", size=self.red_half, rgba=[0.8, 0.05, 0.05, 1])
        self.cubeB = BoxObject("cubeB", size=self.green_half, rgba=[0.05, 0.45, 0.1, 1])
        self.model = ManipulationTask(arena, [self.robots[0].robot_model], [self.cubeA, self.cubeB])

    def _reset_internal(self):
        SingleArmEnv._reset_internal(self)
        if not self.deterministic_reset:
            rng = np.random.default_rng(self.layout_seed)
            xy = rng.uniform([-0.14, -0.10], [-0.05, 0.10])
            # Start with axis-aligned blocks; rotation generalization is a later stage.
            for obj, pos in ((self.cubeA, [*xy, 0.811]),
                             (self.cubeB, [*self.stack_xy, 0.811])):
                self.sim.data.set_joint_qpos(obj.joints[0], np.r_[pos, 1., 0., 0., 0.])

    def geometry(self):
        a = self.sim.data.body_xpos[self.cubeA_body_id].copy()
        b = self.sim.data.body_xpos[self.cubeB_body_id].copy()
        ra = self.sim.data.body_xmat[self.cubeA_body_id].reshape(3, 3)
        rb = self.sim.data.body_xmat[self.cubeB_body_id].reshape(3, 3)
        # Full oriented footprint rather than centre-only success.
        extent = np.abs(ra) @ self.red_half
        table_contact = self.check_contact(self.cubeA, "table_collision")
        support_contact = self.check_contact(self.cubeA, self.cubeB)
        finger_contact = self.check_contact(self.robots[0].gripper, self.cubeA)
        flat = ra[2, 2] > np.cos(np.deg2rad(10))
        slot = (np.all(np.abs(a[:2] - self.slot_xy) + extent[:2] < self.slot_half)
                and abs(a[2] - 0.81) < 0.004 and table_contact and flat and not finger_contact)
        local = rb.T @ (a - b)
        stack_extent = np.abs(rb.T @ ra) @ self.red_half
        stack = (np.all(np.abs(local[:2]) + stack_extent[:2] < self.green_half[:2] + 0.002)
                 and abs(local[2] - 0.02) < 0.004 and support_contact and flat
                 and rb[2, 2] > np.cos(np.deg2rad(10)) and not finger_contact
                 and self.check_contact(self.cubeB, "table_collision")
                 and np.linalg.norm(b[:2] - self.stack_xy) < 0.01)
        return {"red_xyz": a.tolist(), "green_xyz": b.tolist(),
                "slot": bool(slot), "stack": bool(stack),
                "finger_contact": bool(finger_contact), "table_contact": bool(table_contact),
                "support_contact": bool(support_contact)}

    def _check_success(self):
        return self.geometry()[self.task_name]

    def reward(self, action=None):
        return float(self._check_success())


def make_env(task, seed, image_size=256, render=True):
    from robosuite.controllers import load_controller_config
    return CustomGoalPair(
        task=task, layout_seed=seed, robots="Panda", initialization_noise=None,
        controller_configs=load_controller_config(default_controller="OSC_POSE"),
        has_renderer=False, has_offscreen_renderer=render, use_camera_obs=render,
        camera_names=list(CAMERAS), camera_heights=image_size, camera_widths=image_size,
        control_freq=20, horizon=600, ignore_done=True, hard_reset=False,
    )
