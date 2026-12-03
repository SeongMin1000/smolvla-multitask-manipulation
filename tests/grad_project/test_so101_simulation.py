"""Offline camera geometry, motor semantics and five-block placement criteria."""

import numpy as np
import pytest

from lerobot.grad_project.simulation.calibration import (
    COLORS,
    MotorUnits,
    block_detections,
    camera_parameters,
    project,
    table_intersections,
)
from lerobot.grad_project.simulation.tasks import placement_errors


def test_jaw_units_use_encoder_span_instead_of_degrees():
    units = MotorUnits(-0.17, 2.15)
    commands = np.array([[10, 20, -30, 40, 50, 0], [1, -2, 3, 4, 5, 100]], dtype=float)
    q = units.to_sim(commands)
    np.testing.assert_allclose(q[:, 5], [-0.17, 1.98])
    np.testing.assert_allclose(q[0, :5], np.deg2rad(commands[0, :5]))
    np.testing.assert_allclose(units.from_sim(q), commands)
    assert q[1, 5] != pytest.approx(np.deg2rad(100))


def test_motor_values_must_be_finite_and_six_dimensional():
    units = MotorUnits(0, 2)
    for values in [np.zeros(5), np.full(6, np.nan)]:
        with pytest.raises(ValueError):
            units.to_sim(values)


def test_initial_scene_detects_dark_navy_and_the_rear_green_block():
    pytest.importorskip("cv2")
    image = np.full((480, 640, 3), 190, dtype=np.uint8)
    image[65:95, 510:545] = [24, 42, 30]
    image[210:250, 20:60] = [15, 12, 28]
    image[40:200, 260:350] = [47, 24, 82]  # Arm component is too large to be a block.
    detected = block_detections(image, roi_y=(40, 420))
    assert set(detected) == {"green", "blue"}
    np.testing.assert_allclose(detected["blue"]["pixel"], [39.5, 229.5], atol=1)


def test_explicit_sensor_zero_offsets_are_reversible():
    units = MotorUnits(-0.17, 2.15, (1, 2, 3, 4, 5))
    values = np.array([10, 20, 30, 40, 50, 25.0])
    np.testing.assert_allclose(units.from_sim(units.to_sim(values)), values)
    np.testing.assert_allclose(units.to_sim(values)[:5], np.deg2rad([11, 22, 33, 44, 55]))


def test_postgrasp_initialization_does_not_attach_block_during_physics(tmp_path):
    pytest.importorskip("mujoco")
    import json

    from lerobot.grad_project.paths import lerobot_root
    from lerobot.grad_project.simulation.environment import SO101Environment
    from lerobot.grad_project.simulation.scene import build

    cfg = json.loads((lerobot_root() / "project/config/simulation/so101_dataset_v1.json").read_text())
    env = SO101Environment(build(cfg, tmp_path / "scene"), cfg, render=False)
    try:
        pose = [-5.8, -14.8, -19.7, 80.1, -23.4, 20]
        env.reset(pose)
        env.initialize_held("red")
        before = env.block_positions()["red"].copy()
        closed = np.array(pose, dtype=float)
        closed[5] = 0
        for _ in range(30):
            env.step(closed)
        assert env.block_positions()["red"][2] > before[2] - 0.025
        opened = closed.copy()
        opened[5] = 100
        for _ in range(60):
            env.step(opened)
        assert env.block_positions()["red"][2] < before[2] - 0.05
        assert env.model.neq == 0
    finally:
        env.close()


def test_closed_loop_repredicts_from_resulting_state_without_resets():
    from lerobot.grad_project.simulation.rollout import closed_loop

    class ToyWorld:
        def __init__(self):
            self.value = np.zeros(6)

        def state(self):
            return self.value.copy()

        def observation(self, task):
            return {"state": self.state(), "task": task}

        def step(self, command):
            self.value = command.copy()
            return self.state()

        def block_positions(self):
            return {"red": np.zeros(3)}

        def reset(self):
            raise AssertionError("GT resetting is forbidden inside a rollout")

    world = ToyWorld()
    inputs = []

    def predictor(observation):
        inputs.append(observation["state"].copy())
        return observation["state"][None, :] + np.arange(1, 51)[:, None] * np.ones((1, 6))

    rows = list(closed_loop(world, predictor, "Task2", 6, 2))
    assert [r["after"][0] for r in rows] == [1, 2, 3, 4, 5, 6]
    assert [value[0] for value in inputs] == [0, 2, 4]
    assert [r["renewed"] for r in rows] == [True, False, True, False, True, False]


def test_pixel_ray_intersection_is_inverse_to_projection():
    camera = camera_parameters([np.pi, 0, 0, 0, 0, 1, np.log(600)])
    points = np.array([[0, 0, 0.02], [0.1, 0.1, 0.02], [-0.2, -0.1, 0.02]])
    pixels = project(points, camera)
    np.testing.assert_allclose(table_intersections(pixels, camera, 0.02), points, atol=1e-12)
    axes = np.array(camera["xyaxes"]).reshape(2, 3)
    np.testing.assert_allclose(axes @ axes.T, np.eye(2), atol=1e-12)
    assert camera["position"][2] > 0


def test_one_lifted_block_in_target_is_not_success():
    goals = {color: [0.3, i * 0.04, 0] for i, color in enumerate(COLORS)}
    positions = {color: np.array(goals[color]) + [0, 0, 0.01] for color in COLORS}
    assert all(r["position_ok"] for r in placement_errors(positions, 0, 1, goals).values())
    positions["red"][2] = 0.12
    assert not placement_errors(positions, 0, 1, goals)["red"]["position_ok"]
    positions["blue"][:2] += 0.025
    assert not placement_errors(positions, 0, 1, goals)["blue"]["position_ok"]


def test_stacking_checks_color_order_height_and_horizontal_alignment():
    goals = {"stack": [0.25, 0, 0]}
    positions = {c: [0.25, 0, 0.01 + 0.02 * i] for i, c in enumerate(COLORS)}
    assert all(r["position_ok"] for r in placement_errors(positions, 0, 2, goals).values())
    positions["yellow"], positions["green"] = positions["green"], positions["yellow"]
    result = placement_errors(positions, 0, 2, goals)
    assert not result["yellow"]["position_ok"]
    assert not result["green"]["position_ok"]


def test_mujoco_contacts_and_exact_control_clock(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    import json

    from lerobot.grad_project.paths import lerobot_root
    from lerobot.grad_project.simulation.environment import SO101Environment
    from lerobot.grad_project.simulation.scene import build

    cfg = json.loads((lerobot_root() / "project/config/simulation/so101_dataset_v1.json").read_text())
    env = SO101Environment(build(cfg, tmp_path / "scene"), cfg, render=False)
    try:
        initial = env.state()
        for _ in range(30):
            env.step(initial)
        assert env.data.time == pytest.approx(1.0, abs=1e-10)
        assert env.elapsed_steps == 30
        assert np.isfinite(env.data.qpos).all()
        # An ungrasped far block must be supported by the physical table.
        z = env.block_positions()["yellow"][2]
        assert z == pytest.approx(cfg["table"]["height_m"] + 0.01, abs=0.002)
        assert env.model.nv > 6 and env.model.nu == 6
        assert env.data.ncon > 0
        assert isinstance(env.model, mujoco.MjModel)
    finally:
        env.close()


def test_cad_zero_offsets_shift_limits_without_clamping_logical_commands(tmp_path):
    pytest.importorskip("mujoco")
    import json

    from lerobot.grad_project.paths import lerobot_root
    from lerobot.grad_project.simulation.environment import SO101Environment
    from lerobot.grad_project.simulation.scene import build

    cfg = json.loads((lerobot_root() / "project/config/simulation/so101_dataset_v1.json").read_text())
    env = SO101Environment(build(cfg, tmp_path / "scene"), cfg, render=False)
    try:
        from lerobot.grad_project.simulation.calibration import JOINTS

        limits = env.model.actuator_ctrlrange[env.actuator_ids]
        for i, name in enumerate(JOINTS[:5]):
            expected = np.deg2rad(np.array(cfg["joint_limits_deg"][name]) + cfg["joint_offsets_deg"][i])
            np.testing.assert_allclose(limits[i], expected, atol=1e-10)
            lo, hi = env.model.jnt_range[env.joint_ids[i]]
            assert lo <= env.data.qpos[env.qpos_ids[i]] <= hi
        target = env.units.to_sim(cfg["initial_state"])
        np.testing.assert_allclose(np.clip(target, limits[:, 0], limits[:, 1]), target)
    finally:
        env.close()


def test_default_scene_uses_runtime_observe_without_an_in_hand_block(tmp_path):
    pytest.importorskip("mujoco")
    import json

    from lerobot.grad_project.paths import lerobot_root
    from lerobot.grad_project.simulation.calibration import JOINTS
    from lerobot.grad_project.simulation.environment import SO101Environment
    from lerobot.grad_project.simulation.scene import build

    root = lerobot_root()
    cfg = json.loads((root / "project/config/simulation/so101_dataset_v1.json").read_text())
    runtime = json.loads((root / "project/config/runtime.json").read_text())["poses"]["observe"]
    expected = [runtime[j + ".pos"] for j in JOINTS]
    env = SO101Environment(build(cfg, tmp_path / "scene"), cfg, render=False)
    try:
        np.testing.assert_allclose(env.state(), expected, atol=1e-5)
        assert not cfg.get("initial_held_color")
        for color in COLORS:
            assert env.block_positions()[color][2] == pytest.approx(0.0101)
        for _ in range(30):
            env.step(expected)
        assert np.max(np.abs(env.state()[:5] - expected[:5])) < 3.0
    finally:
        env.close()


def test_segmented_contact_preset_preserves_cameras_inertias_and_free_blocks(tmp_path):
    mujoco = pytest.importorskip("mujoco")
    import copy
    import json

    from lerobot.grad_project.paths import lerobot_root
    from lerobot.grad_project.simulation.environment import SO101Environment
    from lerobot.grad_project.simulation.scene import build

    root = lerobot_root()
    candidate = json.loads((root / "project/config/simulation/so101_cad_contact_hard.json").read_text())
    baseline = copy.deepcopy(candidate)
    baseline["finger_collision"] = "cad_pad_boxes"
    before = SO101Environment(build(baseline, tmp_path / "before"), baseline, render=False)
    after = SO101Environment(build(candidate, tmp_path / "after"), candidate, render=False)
    try:
        for field in ("body_mass", "body_inertia", "cam_pos", "cam_quat", "cam_fovy"):
            np.testing.assert_array_equal(getattr(before.model, field), getattr(after.model, field))
        np.testing.assert_array_equal(before.data.qpos, after.data.qpos)
        assert after.model.neq == 0  # No grasp attachment or automatic block alignment.
        assert after.model.npair == 45  # Nine CAD pieces against five blocks only.
        for part in candidate["finger_contact_parts"]:
            geom = after.id("geom", part["name"])
            assert after.model.geom_type[geom] == mujoco.mjtGeom.mjGEOM_MESH
            assert after.model.geom_group[geom] == 3
        for color in COLORS:
            joint = after.id("joint", "free_" + color)
            assert after.model.jnt_type[joint] == mujoco.mjtJoint.mjJNT_FREE
        # A free block outside the hand must fall onto the physical table.
        first = after.block_joints["yellow"]
        after.data.qpos[first : first + 3] = [0.36, 0.32, 0.10]
        after.mj.mj_forward(after.model, after.data)
        for _ in range(60):
            after.step(candidate["initial_state"])
        assert after.block_positions()["yellow"][2] == pytest.approx(0.01, abs=0.002)
    finally:
        before.close()
        after.close()
