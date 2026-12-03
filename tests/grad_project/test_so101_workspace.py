"""User-measured workspace and support: white-edge datum, paper and full board."""

import json

import numpy as np
import pytest

from lerobot.grad_project.simulation.workspace import measured_bounds


@pytest.fixture
def workspace(tmp_path):
    pytest.importorskip("mujoco")
    from lerobot.grad_project.paths import lerobot_root
    from lerobot.grad_project.simulation.environment import SO101Environment
    from lerobot.grad_project.simulation.scene import build

    cfg = json.loads((lerobot_root() / "project/config/simulation/so101_dataset_v1.json").read_text())
    env = SO101Environment(build(cfg, tmp_path / "scene"), cfg, render=False)
    try:
        yield env, cfg
    finally:
        env.close()


def test_measured_board_and_white_edge_datum_are_preserved_in_geometries(workspace):
    env, cfg = workspace
    t = cfg["table"]
    back, front, left, right = measured_bounds(t)
    base = env.id("geom", "checker_base")
    np.testing.assert_allclose(2 * env.model.geom_size[base, :2], [0.80, 0.805], atol=1e-12)
    np.testing.assert_allclose(env.model.geom_pos[base, :2], [(back + front) / 2, (left + right) / 2])
    target = env.id("geom", "target_front")
    paint_center_x = env.model.geom_pos[target, 0]
    paint_half = env.model.geom_size[target, 0]
    distance = t["target_inner_edge_distance_m"]
    if t.get("target_datum_edge", "front") == "front":
        assert front - (paint_center_x - paint_half) == pytest.approx(distance)
        assert front - (paint_center_x + paint_half) == pytest.approx(distance - t["border_m"])
    else:
        back_paint = env.id("geom", "target_back")
        px, half = env.model.geom_pos[back_paint, 0], env.model.geom_size[back_paint, 0]
        assert (px + half) - back == pytest.approx(distance)
        assert (px - half) - back == pytest.approx(distance - t["border_m"])
    left_line = env.id("geom", "target_left")
    right_line = env.id("geom", "target_right")
    inner_length = (env.model.geom_pos[right_line, 1] - env.model.geom_size[right_line, 1]) - (
        env.model.geom_pos[left_line, 1] + env.model.geom_size[left_line, 1]
    )
    back_line = env.id("geom", "target_back")
    inner_width = (paint_center_x - paint_half) - (
        env.model.geom_pos[back_line, 0] + env.model.geom_size[back_line, 0]
    )
    assert inner_length == pytest.approx(0.20)
    assert inner_width == pytest.approx(0.10)
    assert paint_half * 2 == pytest.approx(0.02)


def test_checker_pattern_and_paper_stay_within_board(workspace):
    env, cfg = workspace
    back, front, left, right = measured_bounds(cfg["table"])
    count = 0
    for index in range(env.model.ngeom):
        name = env.model.geom(index).name or ""
        if not name.startswith("checker_") or name == "checker_base":
            continue
        low = env.model.geom_pos[index, :2] - env.model.geom_size[index, :2]
        high = env.model.geom_pos[index, :2] + env.model.geom_size[index, :2]
        assert low[0] >= back - 1e-10 and high[0] <= front + 1e-10
        assert low[1] >= left - 1e-10 and high[1] <= right + 1e-10
        count += 1
    assert count > 200  # Full-board motif under paper, rather than the former four-row strip.
    paper = env.id("geom", "table")
    assert env.model.geom_pos[paper, 2] > cfg["table"]["height_m"]
    assert env.model.geom_contype[paper] == 0


def test_all_five_initial_blocks_have_support_including_rear_green(workspace):
    env, cfg = workspace
    initial_xy = {name: point[:2].copy() for name, point in env.block_positions().items()}
    for _ in range(60):
        env.step(cfg["initial_state"])
    for name, point in env.block_positions().items():
        assert point[2] == pytest.approx(cfg["table"]["height_m"] + 0.01, abs=0.002)
        assert np.linalg.norm(point[:2] - initial_xy[name]) < 0.005


@pytest.mark.parametrize("datum", ["front", "robot_side"])
def test_reference_side_is_explicit_and_does_not_change_total_board_size(datum):
    table = {
        "target_center_m": [0.3, 0, 0],
        "target_width_m": 0.1,
        "target_datum_edge": datum,
        "target_inner_edge_distance_m": 0.25,
        "board_center_y_m": 0,
        "checker": {"width_m": 0.80, "depth_m": 0.80},
    }
    back, front, left, right = measured_bounds(table)
    assert front - back == pytest.approx(0.80)
    assert right - left == pytest.approx(0.80)
    if datum == "robot_side":
        assert 0.25 - back == pytest.approx(0.25)
    else:
        assert front - 0.35 == pytest.approx(0.25)
