"""Geometric spawn guarantees; simulator/controller integration has a separate report."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('mujoco')
from lerobot.grad_project.simulation.grid_zones import Zone, camera_visible, candidates, sample_layout, settings


@pytest.fixture
def cfg():
    return json.loads((Path(__file__).parents[2] / 'project/config/simulation/five_block_goal_pair.json').read_text())


def make_zones(cfg):
    return [Zone(f'Z{i:02d}', c.row, c.column, c.center, c.size, c.size_y)
            for i, c in enumerate(candidates(cfg).values(), 1)]


@pytest.mark.parametrize('factor', [1.5, 1.75, 2.0])
def test_size_tracks_physical_block_and_symmetry(cfg, factor):
    cfg['grid_zones']['layout'] = 'centered'
    cfg['block_size'] = [.05, .04, .02]
    cfg['grid_zones']['size_factor'] = factor
    cells = candidates(cfg)
    assert cells
    for (i, j), cell in cells.items():
        assert cell.size == pytest.approx(.05 * factor)
        mirror = cells[i, -j]
        assert mirror.center[0] == pytest.approx(cell.center[0])
        assert mirror.center[1] == pytest.approx(-cell.center[1])
        assert np.all(np.abs(cell.center) + cell.size / 2 <= np.array(cfg['table_size'][:2]) / 2)


@pytest.mark.parametrize('factor', [1.49, 2.01])
def test_reject_unsafe_size_factor(cfg, factor):
    cfg['grid_zones']['size_factor'] = factor
    with pytest.raises(ValueError):
        candidates(cfg)


def test_rotated_blocks_distractors_and_explicit_start(cfg):
    zones = make_zones(cfg)
    lookup = {z.id: z for z in zones}
    for seed in range(80):
        start = zones[seed % len(zones)].id
        result = sample_layout(cfg, zones, seed, start, 'green', distractors=3)
        assert result == sample_layout(cfg, zones, seed, start, 'green', distractors=3)
        assert result['green']['zone_id'] == start
        assert len({r['zone_id'] for r in result.values()}) == 8
        for r in result.values():
            lo, hi = lookup[r['zone_id']].bounds
            x, ext = np.array(r['xy']), np.array(r['extent'])
            assert np.all(x-ext >= lo) and np.all(x+ext <= hi)
            exclusion = np.array(cfg['target_inner_size'])/2 + cfg['target_border_width']
            assert np.any(np.abs(x-cfg['target_center'])-ext >= exclusion)
        xy = np.array([r['xy'] for r in result.values()])
        distance = np.linalg.norm(xy[:, None]-xy[None, :], axis=2)
        np.fill_diagonal(distance, np.inf)
        assert distance.min() >= settings(cfg)['min_center_distance']


def test_invalid_zone_and_capacity_fail_loudly(cfg):
    zones = make_zones(cfg)
    with pytest.raises(ValueError, match='Unknown start zone'):
        sample_layout(cfg, zones, 0, 'Z99999')
    with pytest.raises(ValueError, match='Not enough'):
        sample_layout(cfg, zones[:4], 0)


def test_fov_uses_depth_margin_and_fixed_camera():
    model = SimpleNamespace(camera_name2id=lambda _: 0, cam_bodyid=np.array([0]), cam_fovy=np.array([90.]))
    data = SimpleNamespace(cam_xmat=np.eye(3).reshape(1,9), cam_xpos=np.zeros((1,3)))
    env = SimpleNamespace(sim=SimpleNamespace(model=model,data=data),camera_names=['view'],camera_widths=[512],camera_heights=[512])
    g = {'camera_names':['view'],'fov_margin_fraction':.1}
    assert camera_visible(env, [[.7,0,-1]], g)
    assert not camera_visible(env, [[.9,0,-1]], g)
    assert not camera_visible(env, [[0,0,1]], g)
    model.cam_bodyid[0] = 1
    with pytest.raises(ValueError, match='moves'):
        camera_visible(env, [[0,0,-1]], g)


def test_border_tiling_no_moat_and_complete_surround(cfg):
    cells = candidates(cfg)
    dims = next(iter(cells.values())).dimensions
    np.testing.assert_allclose(dims, [.075,.0625], atol=1e-10)
    origin = np.array(cfg['target_center'])
    exclusion = np.array(cfg['target_inner_size'])/2 + cfg['target_border_width'] + .005
    for axis in [0,1]:
        for sign in [-1,1]:
            # Verify coverage along the entire target side, including corners.
            for offset in np.linspace(-exclusion[1-axis]+1e-6, exclusion[1-axis]-1e-6, 61):
                point = origin.copy()
                point[axis] += sign * (exclusion[axis] + 1e-7)
                point[1-axis] += offset
                assert any(np.all(point >= z.bounds[0]-1e-10) and np.all(point <= z.bounds[1]+1e-10)
                           for z in cells.values())
    for (i,j),z in cells.items():
        assert (i,-j) in cells
        for step in [(2,0),(0,2)]:
            other = cells.get((i+step[0],j+step[1]))
            if other:
                axis=0 if step[0] else 1
                assert z.bounds[1][axis] == pytest.approx(other.bounds[0][axis], abs=1e-10)
