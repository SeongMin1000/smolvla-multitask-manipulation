import copy
import json
from pathlib import Path

import numpy as np
import pytest

from lerobot.grad_project.simulation.grid_zones import Zone
from lerobot.grad_project.simulation.scenario_layout import camera_offset, validate_layout


def test_micro_directions_are_camera_relative_and_exact_distance():
    # Camera rotated around vertical: right/up must not be hard-coded world axes.
    angle = .37
    rz = np.array([[np.cos(angle), -np.sin(angle), 0],
                   [np.sin(angle), np.cos(angle), 0], [0, 0, 1]])
    tilt = .2
    rot = rz @ np.array([[1., 0., 0.], [0., np.cos(tilt), -np.sin(tilt)],
                         [0., np.sin(tilt), np.cos(tilt)]])
    pos = np.array([.1, -.1, 1.8])
    xy = np.array([-.05, .2])
    for label, axis, sign in [('좌', 0, -1), ('우', 0, 1), ('상', 1, 1), ('하', 1, -1)]:
        delta = camera_offset(xy, .81, pos, rot, label, .002)
        def project(point):
            cam = rot.T @ (np.r_[point, .81] - pos)
            return cam[:2] / -cam[2]
        change = project(xy + delta) - project(xy)
        assert change[axis] * sign > 0
        assert abs(change[1-axis]) < 1e-10
        assert np.linalg.norm(delta) == pytest.approx(.002)
    assert np.all(camera_offset(xy, .81, pos, rot, '중앙', .002) == 0)


def layout_fixture():
    cfg = json.loads(Path('project/config/simulation/five_block_goal_pair.json').read_text())
    zones, layout = [], {}
    for i, name in enumerate(cfg['order']):
        cell = Zone(f'Z{i+1:02}', 0, i, (.2, -.2 + i * .1), .075, .0625)
        zones.append(cell)
        layout[name] = dict(zone_id=cell.id, xy=list(cell.center), yaw=0.)
    return cfg, zones, layout


def test_layout_rejects_footprint_duplicate_and_spacing():
    cfg, zones, layout = layout_fixture()
    validate_layout(cfg, zones, layout)
    bad = copy.deepcopy(layout)
    bad['red']['xy'][0] += .02
    with pytest.raises(ValueError, match='envelope'):
        validate_layout(cfg, zones, bad)
    bad = copy.deepcopy(layout)
    bad['red']['zone_id'] = bad['yellow']['zone_id']
    with pytest.raises(ValueError, match='Duplicate'):
        validate_layout(cfg, zones, bad)
    # Adjacent 6.25cm cells are distinct, but fail the configured7.5cm rule.
    zones[1] = Zone('Z02', 0, 1, (.2, -.1375), .075, .0625)
    layout['yellow']['xy'] = list(zones[1].center)
    with pytest.raises(ValueError, match='center distance'):
        validate_layout(cfg, zones, layout)


def test_task1_slot_mapping_does_not_follow_pick_order():
    from lerobot.grad_project.simulation.five_block_goal_pair import FiveBlockGoalPair
    from types import SimpleNamespace
    env = object.__new__(FiveBlockGoalPair)
    cfg, _, _ = layout_fixture()
    env.cfg = cfg
    env.order = list(reversed(cfg['order']))
    env.half = np.array(cfg['block_size']) / 2
    env.center = np.array(cfg['target_center'])
    slots = env.center + np.array(cfg['slot_offsets'])
    env.slot_by_color = dict(zip(cfg['order'], slots))
    env.body_ids = {n: i for i, n in enumerate(cfg['order'])}
    env.blocks = {n: n for n in cfg['order']}
    env.robots = [SimpleNamespace(gripper='gripper')]
    env.sim = SimpleNamespace(data=SimpleNamespace(
        body_xpos=np.column_stack([slots, np.full(5, cfg['table_z'] + env.half[2])]),
        body_xmat=np.tile(np.eye(3).reshape(1, 9), (5, 1))))
    env.check_contact = lambda a, b: b == 'table_collision'
    assert env.geometry()['slot']
    assert all(env.geometry()['slot_each'])


def test_invalid_micro_label_fails():
    with pytest.raises(ValueError, match='micro-position'):
        camera_offset([0, 0], .8, np.array([0, 0, 2]), np.eye(3), 'unknown', .002)


def test_spacing_waiver_still_rejects_physical_overlap():
    cfg, zones, layout = layout_fixture()
    cfg['grid_zones']['min_center_distance'] = 0
    zones[1] = Zone('Z02', 0, 1, (.2, -.1375), .075, .0625)
    layout['yellow']['xy'] = list(zones[1].center)
    validate_layout(cfg, zones, layout)  # 62.5 mm spacing is allowed.
    zones[1] = Zone('Z02', 0, 1, (.2, -.17), .075, .0625)
    layout['yellow']['xy'] = list(zones[1].center)
    with pytest.raises(ValueError, match='footprints overlap'):
        validate_layout(cfg, zones, layout)
