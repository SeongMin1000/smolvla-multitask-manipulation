"""Offline camera geometry, motor semantics and five-block placement criteria."""

import numpy as np
import pytest

from lerobot.grad_project.simulation.calibration import (
    COLORS,
    MotorUnits,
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
