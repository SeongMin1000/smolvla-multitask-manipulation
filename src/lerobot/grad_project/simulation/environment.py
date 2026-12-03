"""Physics-backed joint-position environment with newly rendered observations each step."""

from __future__ import annotations

import numpy as np

from lerobot.grad_project.simulation.calibration import COLORS, JOINTS, MotorUnits


class SO101Environment:
    """No robot drivers, GT video feedback, automatic success termination or snapping."""

    def __init__(self, scene_path, config, render=True):
        import mujoco

        self.mj = mujoco
        self.config = config
        self.model = mujoco.MjModel.from_xml_path(str(scene_path))
        self.data = mujoco.MjData(self.model)
        self.units = MotorUnits(*config["jaw_unit_mapping"], tuple(config.get("joint_offsets_deg", [0] * 5)))
        self.joint_ids = np.array([self.id("joint", j) for j in JOINTS])
        self.qpos_ids = self.model.jnt_qposadr[self.joint_ids]
        self.dof_ids = self.model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = np.array([self.id("actuator", j) for j in JOINTS])
        self.block_joints = {c: int(self.model.jnt_qposadr[self.id("joint", "free_" + c)]) for c in COLORS}
        self.renderer = mujoco.Renderer(self.model, 480, 640) if render else None
        self.elapsed_steps = 0
        self.show_zone_overlay = bool(config.get("show_zone_overlay", False))
        self.reset()

    def id(self, kind, name):
        value = self.mj.mj_name2id(self.model, getattr(self.mj.mjtObj, "mjOBJ_" + kind.upper()), name)
        if value < 0:
            raise ValueError(f"Missing {kind}:{name}")
        return value

    def reset(self, state=None, blocks=None):
        default_scene = state is None
        self.mj.mj_resetData(self.model, self.data)
        self.set_pose(self.config["initial_state"] if state is None else state)
        for color in COLORS:
            value = (self.config["initial_blocks"] if blocks is None else blocks)[color]
            first = self.block_joints[color]
            self.data.qpos[first : first + 3] = value["position"]
            yaw = value.get("yaw_rad", 0.0)
            self.data.qpos[first + 3 : first + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.elapsed_steps = 0
        self.mj.mj_forward(self.model, self.data)
        if default_scene and self.config.get("initial_held_color"):
            self.initialize_held(self.config["initial_held_color"])
        return self.state()

    def set_pose(self, state):
        """Explicit reset/static comparison only; never called by step or policy rollout."""
        converted = self.units.to_sim(state)
        self.data.qpos[self.qpos_ids] = converted
        self.data.qvel[self.dof_ids] = 0
        self.data.ctrl[self.actuator_ids] = converted
        self.mj.mj_forward(self.model, self.data)

    def state(self):
        values = self.units.from_sim(self.data.qpos[self.qpos_ids]).astype(np.float32)
        values[5] = np.clip(values[5], 0, 100)
        return values

    def initialize_held(self, color):
        """One-time post-grasp initial condition; no weld or repeated attachment."""
        from scipy.spatial.transform import Rotation

        body = self.id("body", "gripper")
        rotation = self.data.xmat[body].reshape(3, 3)
        position = self.data.xpos[body] + rotation @ np.array(self.config["held_object_local_m"])
        quat = Rotation.from_matrix(rotation @ np.diag([1, -1, -1])).as_quat()
        first = self.block_joints[color]
        self.data.qpos[first : first + 3] = position
        self.data.qpos[first + 3 : first + 7] = np.r_[quat[3], quat[:3]]
        self.mj.mj_forward(self.model, self.data)

    def step(self, command):
        converted = self.units.to_sim(command)
        limits = self.model.actuator_ctrlrange[self.actuator_ids]
        converted = np.clip(converted, limits[:, 0], limits[:, 1])
        self.data.ctrl[self.actuator_ids] = converted
        for _ in range(20):
            self.mj.mj_step(self.model, self.data)
        self.elapsed_steps += 1
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise RuntimeError("Nonfinite physics state")
        return self.state()

    def image(self, camera):
        if self.renderer is None:
            raise RuntimeError("Renderer disabled")
        self.renderer.update_scene(self.data, camera=camera)
        rgb = self.renderer.render().copy()
        if camera == "top" and self.show_zone_overlay and "spawn_zones" in self.config:
            from lerobot.grad_project.simulation.so101_grid_zones import overlay_image

            rgb = overlay_image(self, rgb, self.config["spawn_zones"])
        return rgb

    def set_zone_overlay(self, show):
        """Toggle a projected debug overlay; physics state is unchanged."""
        self.show_zone_overlay = bool(show)

    def observation(self, task):
        return {
            "observation.images.top": self.image("top"),
            "observation.images.wrist": self.image("wrist"),
            "observation.state": self.state(),
            "task": task,
        }

    def block_positions(self):
        return {c: self.data.xpos[self.id("body", "block_" + c)].copy() for c in COLORS}

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
