import copy
import json
from pathlib import Path

import numpy as np
import pytest

from lerobot.grad_project.simulation.block_angles import nearest_square_turn, sample_yaw, valid_yaw
from lerobot.grad_project.simulation.grid_zones import Zone, sample_layout
from lerobot.grad_project.simulation.scenario_layout import validate_layout


def test_old_random_sequence_preserved_and_discrete_values_reproducible():
    cfg = {'yaw_range_degrees': [-15, 15]}
    a, b = np.random.default_rng(42), np.random.default_rng(42)
    assert [sample_yaw(cfg, a) for _ in range(30)] == [float(np.deg2rad(b.uniform(-15, 15))) for _ in range(30)]
    cfg['yaw_choices_degrees'] = [0, 20, 45, 75]
    a, b = np.random.default_rng(42), np.random.default_rng(42)
    x = [sample_yaw(cfg, a) for _ in range(100)]
    assert x == [sample_yaw(cfg, b) for _ in range(100)]
    assert set(np.round(np.rad2deg(x), 8)) == {0, 20, 45, 75}
    assert not valid_yaw(cfg, np.deg2rad(12))


def test_all_four_angles_fit_original_46_zones_and_respect_spacing():
    cfg = json.loads(Path('project/config/simulation/five_block_goal_pair_discrete_yaw.json').read_text())
    report = json.loads(Path(cfg['fixed_grid_file']).read_text())
    zones = [Zone(**z) for z in report['zones']]
    assert len(zones) == 46
    for deg in [0, 20, 45, 75]:
        variant = copy.deepcopy(cfg)
        variant['yaw_choices_degrees'] = [deg]
        for seed in range(46):
            layout = sample_layout(variant, zones, seed, start_zone=f'Z{seed+1:02}')
            validate_layout(variant, zones, layout)
            assert all(valid_yaw(variant, item['yaw']) for item in layout.values())
    #45deg is the largest footprint; permit an exact2mm scenario offset, not3mm.
    z = zones[0]
    extent = np.sqrt(2)*.02
    assert extent+.002+cfg['grid_zones']['boundary_padding'] < z.dimensions[1]/2
    assert extent+.003+cfg['grid_zones']['boundary_padding'] > z.dimensions[1]/2


@pytest.mark.parametrize('block,turn', [(0, 0), (20, 20), (45, 45), (75, -15)])
def test_minimum_turn_preserves_square_face_alignment(block, turn):
    result = np.rad2deg(nearest_square_turn(np.deg2rad(block)))
    assert result == pytest.approx(turn)
    assert ((block-result)/90) == pytest.approx(round((block-result)/90))
