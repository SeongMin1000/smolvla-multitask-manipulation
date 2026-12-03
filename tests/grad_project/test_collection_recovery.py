import json
from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.grad_project.simulation.collect_five_block_demos import Collector, DOWN
from lerobot.grad_project.simulation.merge_five_block_collections import merge


def test_recovery_changes_only_selected_zone_grasp_rotation():
    c = Collector.__new__(Collector)
    c.env = SimpleNamespace(spawn_layout={'red': {'zone_id': 'Z01'}, 'blue': {'zone_id': 'Z03'}})
    c.rot = lambda name: np.eye(3)
    c.grasp_yaw_zones = ('Z01', 'Z02')
    c.grasp_yaw_degrees = -90
    np.testing.assert_allclose(c.grasp_rotation('blue'), DOWN)
    red = c.grasp_rotation('red')
    np.testing.assert_allclose(red.T @ red, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(red[:, 2], DOWN[:, 2])
    assert not np.allclose(red, DOWN)
    c.grasp_yaw_degrees = 0
    np.testing.assert_allclose(c.grasp_rotation('red'), DOWN)


def test_slot_quarter_turn_preserves_square_footprint_and_restores_gripper_axis():
    c = Collector.__new__(Collector)
    c.env = SimpleNamespace(spawn_layout={'yellow': {'zone_id': 'Z02'}, 'blue': {'zone_id': 'Z03'}},
                            half=np.array([.02, .02, .01]))
    c.task = 'slot'
    c.slot_placement_yaw_degrees = 90.
    c.grasp_yaw_zones = ('Z01', 'Z02')
    c.rot = lambda name: np.eye(3)
    rotated_grip = np.array([[0., 1., 0.], [-1., 0., 0.], [0., 0., 1.]]) @ DOWN
    placed = c.placement_rotation('yellow', rotated_grip)
    np.testing.assert_allclose(placed, DOWN, atol=1e-12)
    block_after = placed @ rotated_grip.T
    np.testing.assert_allclose(np.abs(block_after) @ c.env.half, c.env.half, atol=1e-12)
    assert block_after[2, 2] == 1.
    np.testing.assert_array_equal(c.placement_rotation('blue', DOWN), DOWN)
    c.task = 'stack'
    np.testing.assert_array_equal(c.placement_rotation('yellow', rotated_grip), rotated_grip)


def source(tmp_path, name, task):
    root = tmp_path / name
    root.mkdir()
    protocol = {key: 1 for key in ('fps', 'cameras', 'image_size', 'image_transform', 'micro_mm',
                'micro_camera', 'state', 'action', 'acceptance', 'config_sha256', 'csv_sha256', 'grid_sha256')}
    protocol['physics_only'] = False
    record = dict(name=task, file=task + '.hdf5', video=task + '.mp4', task=task,
                  episode_plan={'episode': 1}, success=True, final={task: True})
    values = {'protocol.json': protocol, 'scene_config.json': {}, 'accepted.json': [record['file']],
              'summary.json': [record], task + '.json': record}
    for filename, value in values.items():
        (root / filename).write_text(json.dumps(value))
    for filename in (record['file'], record['video'], 'Task1_138ep_Scenario.csv',
                     'Task2_138ep_Scenario.csv', 'scenario_grid.json', 'grid_report.json', 'preflight.json'):
        (root / filename).write_text('fixture')
    return root


def test_merge_preserves_sources_and_rejects_incomplete_or_duplicate(tmp_path):
    a, b = source(tmp_path, 'a', 'slot'), source(tmp_path, 'b', 'stack')
    with pytest.raises(ValueError, match='Incomplete'):
        merge([a], tmp_path / 'incomplete', expected_episodes=1)
    assert not (tmp_path / 'incomplete').exists()
    with pytest.raises(ValueError, match='Duplicate scenario'):
        merge([a, a], tmp_path / 'duplicate', expected_episodes=1)
    merged = tmp_path / 'merged'
    merge([a, b], merged, expected_episodes=1)
    assert len(json.loads((merged / 'accepted.json').read_text())) == 2
    assert (merged / 'slot.hdf5').stat().st_ino == (a / 'slot.hdf5').stat().st_ino
    assert len(json.loads((merged / 'protocol.json').read_text())['merged_sources']) == 2


def test_merge_rejects_failed_episode_even_if_accepted_list_is_wrong(tmp_path):
    a = source(tmp_path, 'a', 'slot')
    records = json.loads((a / 'summary.json').read_text())
    records[0]['success'] = False
    (a / 'summary.json').write_text(json.dumps(records))
    with pytest.raises(ValueError, match='Invalid accepted'):
        merge([a], tmp_path / 'bad', expected_episodes=1)
