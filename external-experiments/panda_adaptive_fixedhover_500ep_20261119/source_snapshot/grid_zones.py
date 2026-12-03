"""Geometry-driven symmetric spawn zones. Grid X=world Y, grid Y=world X.

Reachability is a conservative sampled IK filter, not a guarantee of collision-
free manipulation. Camera frustum checks do not guarantee lack of arm occlusion.
"""

import hashlib
import itertools
import json
import uuid
from pathlib import Path
from importlib.metadata import version
from collections import Counter
from dataclasses import asdict, dataclass

import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from lerobot.grad_project.simulation.block_angles import sample_yaw, yaw_choices, nearest_square_turn

_CACHE = {}
DOWN = np.diag([-1., 1., -1.])


def fixed_grid(env, path):
    """Preserve an approved zone-ID map; validate geometry/FOV, not new grasp IK."""
    from lerobot.grad_project.paths import lerobot_root
    report = json.loads((lerobot_root() / path).read_text())
    cfg, g = env.cfg, settings(env.cfg)
    for key in ('block_size_m', 'target_center', 'target_inner_size'):
        source = 'block_size' if key == 'block_size_m' else key
        if not np.allclose(report[key], cfg[source]):
            raise ValueError(f'Fixed grid scene mismatch: {source}')
    zones = [Zone(**{**z, 'center': tuple(z['center'])}) for z in report['zones']]
    cells = candidates(cfg)
    for z in zones:
        c = cells.get((z.row, z.column))
        if c is None or not np.allclose(c.center, z.center) or not np.allclose(c.dimensions, z.dimensions):
            raise ValueError(f'Fixed zone geometry changed: {z.id}')
        lo, hi = z.bounds
        volume = list(itertools.product([lo[0], hi[0]], [lo[1], hi[1]],
                         [cfg['table_z'], cfg['table_z']+cfg['block_size'][2]]))
        if not camera_visible(env, volume, g):
            raise ValueError(f'Fixed zone outside current camera: {z.id}')
    report['fixed_grid_source'] = path
    report['fixed_grid_sha256'] = hashlib.sha256((lerobot_root()/path).read_bytes()).hexdigest()
    report['settings'] = g
    report['spawn_yaw_choices_degrees'] = cfg.get('yaw_choices_degrees')
    report['new_motion_reachability_verified'] = False
    report['limitations'] = ('Fixed historical zone IDs. Geometry and current camera checked. '
        'Historical IK counts do not certify the new angle/adaptive-grasp combinations; use physical motion tests.')
    print_report(report)
    return zones, report


@dataclass(frozen=True)
class Zone:
    id: str
    row: int
    column: int
    center: tuple
    size: float
    size_y: float | None = None

    @property
    def dimensions(self):
        return np.array([self.size, self.size if self.size_y is None else self.size_y])

    @property
    def bounds(self):
        c = np.asarray(self.center)
        return c - self.dimensions / 2, c + self.dimensions / 2


def settings(cfg):
    g = dict(size_factor=2., camera_names=['agentview'], fov_margin_fraction=.06,
             boundary_padding=.004, target_clearance=.01, table_margin=.02,
             joint_margin_degrees=4., min_jacobian_sigma=.008,
             max_offset=.006, min_center_distance=1.875 * max(cfg['block_size'][:2]), ik_samples_per_axis=3,
             max_ik_iterations=100)
    g.update(layout='centered', reach_sampling='whole_cell', controller_validation=True)
    g.update(cfg.get('grid_zones', {}))
    if not 1.5 <= g['size_factor'] <= 2.:
        raise ValueError('grid size_factor must be between 1.5 and 2.0')
    for k in ['boundary_padding', 'target_clearance', 'table_margin', 'max_offset']:
        if g[k] < 0:
            raise ValueError(f'{k} must be non-negative')
    if not 0 <= g['fov_margin_fraction'] < .5:
        raise ValueError('invalid FOV margin')
    if g['ik_samples_per_axis'] < 2:
        raise ValueError('IK sampling must include cell corners')
    return g


def candidates(cfg):
    """Regular lattice anchored at target centre, clipped by table and target."""
    g = settings(cfg)
    if g['layout'] == 'target_border':
        return border_candidates(cfg)
    size = float(max(cfg['block_size'][:2]) * g['size_factor'])
    origin = np.asarray(cfg['target_center'])
    table = np.asarray(cfg['table_size'][:2]) / 2 - g['table_margin']
    # Whole cell must avoid the destination, border and approach clearance.
    exclusion = np.asarray(cfg['target_inner_size']) / 2 + cfg['target_border_width'] + g['target_clearance']
    max_i = int(np.ceil((table[0] + abs(origin[0])) / size))
    max_j = int(np.ceil((table[1] + abs(origin[1])) / size))
    result = {}
    for i in range(-max_i, max_i + 1):
        for j in range(-max_j, max_j + 1):
            xy = origin + np.array([i, j]) * size
            if np.any(np.abs(xy) + size / 2 > table + 1e-10):
                continue
            if np.all(np.abs(xy - origin) < exclusion + size / 2 - 1e-10):
                continue
            result[i, j] = Zone('', i, j, tuple(xy), size)
    return result


def border_candidates(cfg):
    """Tile exactly from the target border; no discarded partial-cell moat.

    Pick rectangular cell dimensions in [1.5,2] block widths so the reserved
    target rectangle spans an integer number of cells along both axes.
    Doubled indices permit even/odd hole widths while preserving j -> -j.
    """
    g = settings(cfg)
    block = max(cfg['block_size'][:2])
    inner = np.asarray(cfg['target_inner_size'])
    outer = inner + 2 * cfg['target_border_width']
    solutions = []
    for gap in np.linspace(.005, .010, 101):
        hole = outer + 2 * gap
        possibilities = [range(int(np.ceil(w / (2 * block) - 1e-9)),
                               int(np.floor(w / (1.5 * block) + 1e-9)) + 1) for w in hole]
        for nx, ny in itertools.product(*possibilities):
            size = hole / [nx, ny]
            solutions.append((abs(gap - g['target_clearance']), -float(np.prod(size)), gap, nx, ny, size))
    if not solutions:
        raise ValueError('Cannot tile target border with 1.5-2x cells and a 5-10mm gap')
    _, _, gap, nx, ny, size = min(solutions, key=lambda x: x[:2])
    origin = np.asarray(cfg['target_center'])
    table = np.asarray(cfg['table_size'][:2]) / 2 - g['table_margin']
    limits = np.ceil((table + np.abs(origin)) / size).astype(int) + 2
    result = {}
    for i in range(-2*limits[0], 2*limits[0]+1):
        if i % 2 != (nx-1) % 2:
            continue
        for j in range(-2*limits[1], 2*limits[1]+1):
            if j % 2 != (ny-1) % 2:
                continue
            xy = origin + np.array([i, j]) * size / 2
            if np.any(np.abs(xy) + size / 2 > table + 1e-10):
                continue
            if abs(i) < nx and abs(j) < ny:
                continue
            result[i,j] = Zone('', i, j, tuple(xy), float(size[0]), float(size[1]))
    return result


def camera_visible(env, points, g):
    """Project world-space cell volume into the *actual* fixed camera frustum."""
    for camera in g['camera_names']:
        cid = env.sim.model.camera_name2id(camera)
        if env.sim.model.cam_bodyid[cid] != 0:
            raise ValueError(f'{camera} moves with the robot; use fixed cameras for spawn FOV')
        rotation = env.sim.data.cam_xmat[cid].reshape(3, 3)
        local = (np.asarray(points) - env.sim.data.cam_xpos[cid]) @ rotation
        depth = -local[:, 2]
        if np.any(depth <= .01):
            return False
        tan = np.tan(np.deg2rad(env.sim.model.cam_fovy[cid]) / 2)
        names = list(env.camera_names)
        k = names.index(camera) if camera in names else None
        aspect = env.camera_widths[k] / env.camera_heights[k] if k is not None else 1.
        projected = local[:, :2] / depth[:, None] / [tan * aspect, tan]
        if np.any(np.abs(projected) > 1 - 2 * g['fov_margin_fraction']):
            return False
    return True


class Reachability:
    """Damped-Jacobian IK on private MjData; never mutates live robot state."""
    def __init__(self, env, g):
        self.model = env.sim.model._model
        self.data = mujoco.MjData(self.model)
        self.initial = env.sim.data.qpos.copy()
        robot = env.robots[0]
        self.qidx = np.asarray(robot._ref_joint_pos_indexes)
        self.vidx = np.asarray(robot._ref_joint_vel_indexes)
        self.site = robot.eef_site_id
        limits = self.model.jnt_range[robot._ref_joint_indexes]
        margin = np.deg2rad(g['joint_margin_degrees'])
        self.low, self.high = limits[:, 0] + margin, limits[:, 1] - margin
        self.g = g
        self.jacp = np.zeros((3, self.model.nv))
        self.jacr = np.zeros_like(self.jacp)
        self.warm = self.initial[self.qidx].copy()
        # Open fingers for the IK contact check.
        for joint, qindex in zip(robot.gripper_joints, robot._ref_gripper_joint_pos_indexes, strict=True):
            jid = env.sim.model.joint_name2id(joint)
            self.initial[qindex] = self.model.jnt_range[jid, 1]
        self.robot_geoms = {i for i in range(self.model.ngeom)
                            if (mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i) or '').startswith(('robot0_', 'gripper0_'))}
        self.table_geom = env.sim.model.geom_name2id('table_collision')

    def solve(self, xyz, yaw=0.):
        target_r = Rotation.from_euler('z', yaw).as_matrix() @ DOWN
        self.data.qpos[:] = self.initial
        self.data.qpos[self.qidx] = np.clip(self.warm, self.low, self.high)
        self.data.qvel[:] = 0
        for _ in range(self.g['max_ik_iterations']):
            mujoco.mj_forward(self.model, self.data)
            pos = np.asarray(xyz) - self.data.site_xpos[self.site]
            rot = Rotation.from_matrix(target_r @ self.data.site_xmat[self.site].reshape(3, 3).T).as_rotvec()
            mujoco.mj_jacSite(self.model, self.data, self.jacp, self.jacr, self.site)
            jac = np.concatenate([self.jacp[:, self.vidx], .2 * self.jacr[:, self.vidx]])
            if np.linalg.norm(pos) < .002 and np.linalg.norm(rot) < .025:
                sigma = float(np.linalg.svd(jac, compute_uv=False)[-1])
                if sigma < self.g['min_jacobian_sigma']:
                    return False, 'near_singularity'
                for c in self.data.contact[:self.data.ncon]:
                    pair = {int(c.geom1), int(c.geom2)}
                    if c.dist < -.0002 and (pair <= self.robot_geoms or
                                           (self.table_geom in pair and pair & self.robot_geoms)):
                        return False, 'robot_collision'
                self.warm = self.data.qpos[self.qidx].copy()
                return True, 'ok'
            error = np.r_[pos, .2 * rot]
            step = jac.T @ np.linalg.solve(jac @ jac.T + .02**2 * np.eye(6), error)
            self.data.qpos[self.qidx] = np.clip(self.data.qpos[self.qidx] + np.clip(step, -.15, .15), self.low, self.high)
        return False, 'ik_or_joint_limit'


def build_grid(env):
    cfg, g = env.cfg, settings(env.cfg)
    env.sim.forward()
    # Hash physical arrays, not mj_saveLastXML text: renderer setup and temporary
    # asset paths can change that text without changing the actual workspace.
    sources = b''.join(Path(__file__).with_name(n).read_bytes() for n in
        ['grid_zones.py', 'five_block_goal_pair.py', 'collect_five_block_demos.py',
         'collect_custom_goal_pair.py', 'grid_zone_overlay.py', 'block_angles.py'])
    m = env.sim.model._model
    physical = b''.join(np.asarray(getattr(m, name)).tobytes() for name in [
        'body_pos', 'body_quat', 'body_mass', 'body_inertia', 'geom_type', 'geom_bodyid',
        'geom_pos', 'geom_quat', 'geom_size', 'geom_contype', 'geom_conaffinity',
        'geom_friction', 'geom_solref', 'geom_solimp', 'jnt_axis', 'jnt_pos', 'jnt_range',
        'dof_damping', 'dof_frictionloss', 'actuator_gear', 'actuator_gainprm',
        'actuator_biasprm', 'actuator_ctrlrange', 'cam_pos', 'cam_quat', 'cam_fovy',
        'mesh_vert', 'mesh_face'])
    camera_state = []
    for name in g['camera_names']:
        cid = env.sim.model.camera_name2id(name)
        k = list(env.camera_names).index(name) if name in env.camera_names else None
        camera_state.append([env.sim.data.cam_xpos[cid].tolist(), env.sim.data.cam_xmat[cid].tolist(),
                             float(env.camera_widths[k] / env.camera_heights[k]) if k is not None else 1.])
    key = hashlib.sha256(sources + physical + json.dumps(dict(cfg=cfg, cameras=camera_state,
        timestep=float(m.opt.timestep), gravity=m.opt.gravity.tolist(),
        mujoco=version('mujoco'), robosuite=version('robosuite')), sort_keys=True).encode() +
        env.sim.data.qpos[env.robots[0]._ref_joint_pos_indexes].tobytes()).hexdigest()
    if key in _CACHE:
        return _CACHE[key]
    from lerobot.grad_project.paths import lerobot_root
    cache = lerobot_root() / 'var/custom_goal_pair/grid_cache' / (key + '.json')
    if cache.exists():
        report = json.loads(cache.read_text())
        zones = [Zone(**{**z, 'center': tuple(z['center'])}) for z in report['zones']]
        _CACHE[key] = (zones, report)
        print_report(report)
        return zones, report
    cells = candidates(cfg)
    reach = Reachability(env, g)
    rejected = Counter()
    kept = {}
    samples = np.linspace(-1, 1, g['ik_samples_per_axis'])
    yaw_values = np.deg2rad([cfg['yaw_range_degrees'][0], 0, cfg['yaw_range_degrees'][1]])
    if yaw_choices(cfg) is not None:
        yaw_values = np.array([nearest_square_turn(x) for x in np.deg2rad(yaw_choices(cfg))])
    # Destination remains at the user's existing, central target location.
    for xy in [env.center, *env.slots]:
        for height in [cfg['block_size'][2] / 2 + .005, .22]:
            ok, reason = reach.solve(np.r_[xy, cfg['table_z'] + height])
            if not ok:
                raise RuntimeError(f'Target Area is not reachable: {xy}, {reason}')
    for index, (ij, cell) in enumerate(cells.items()):
        lo, hi = cell.bounds
        volume = list(itertools.product([lo[0], hi[0]], [lo[1], hi[1]],
                                        [cfg['table_z'], cfg['table_z'] + cfg['block_size'][2]]))
        if not camera_visible(env, volume, g):
            rejected['camera_fov'] += 1
            continue
        # Screen the entire cell: centre, four corners and four edge midpoints.
        span = cell.dimensions / 2
        if g['reach_sampling'] == 'spawn_envelope':
            span = np.minimum(g['max_offset'], span - np.array(cfg['block_size'][:2])/2 - g['boundary_padding'])
        ok, reason = True, 'ok'
        for dx, dy, height, yaw in itertools.product(samples * span[0], samples * span[1],
                [cfg['block_size'][2] / 2 + .005, .22], yaw_values):
            ok, reason = reach.solve(np.r_[np.asarray(cell.center) + [dx, dy], cfg['table_z'] + height], yaw)
            if not ok:
                break
        if ok:
            kept[ij] = cell
        else:
            rejected[reason] += 1
        if (index + 1) % 15 == 0:
            print(f'[grid] screened {index+1}/{len(cells)} cells', flush=True)
    # Actual controller pickup tests further restrict the analytic IK workspace.
    provisional = list(kept.values())
    if g['controller_validation']:
        dynamically_valid, controller_probes = controller_filter(env, provisional)
    else:
        dynamically_valid, controller_probes = set(kept), []
    rejected['controller_probe'] = len(kept) - len(dynamically_valid)
    kept = {ij: c for ij, c in kept.items() if ij in dynamically_valid}
    # Intersection with its reflection: never manufacture an unsafe mirror.
    symmetric = {ij: c for ij, c in kept.items() if (ij[0], -ij[1]) in kept}
    rejected['mirror_partner_invalid'] = len(kept) - len(symmetric)
    zones = [Zone(f'Z{k:02d}', c.row, c.column, c.center, c.size, c.size_y)
             for k, (_, c) in enumerate(sorted(symmetric.items()), 1)]
    if len(zones) < len(env.order):
        raise RuntimeError(f'Only {len(zones)} valid symmetric zones; need {len(env.order)}. Rejections: {rejected}')
    report = dict(total_zones=len(zones), zone_size_m=zones[0].size,
                  zone_dimensions_m=zones[0].dimensions.tolist(), block_size_m=cfg['block_size'],
                  size_factor=g['size_factor'], axis_mapping='grid X=world Y (left/right); grid Y=world X (depth)',
                  mirror_axis=f'world Y={env.center[1]}', cameras=g['camera_names'],
                  candidate_count=len(cells), rejected=dict(rejected),
                  target_center=cfg['target_center'], target_inner_size=cfg['target_inner_size'],
                  settings=g, zones=[asdict(z) for z in zones], rows=[], controller_probes=controller_probes,
                  ik_yaw_degrees=np.rad2deg(yaw_values).tolist(),
                  cache_signature=key,
                  limitations='Sampled IK at configured spawn positions; not a continuous path or occlusion guarantee. Controller probes only when enabled. Maximal symmetric subset of generated tiling, not a global packing optimum.')
    for row in sorted({z.row for z in zones}):
        r = [z for z in zones if z.row == row]
        report['rows'].append(dict(grid_y_world_x=r[0].center[0], row=row, left=sum(z.column < 0 for z in r),
                                  center=sum(z.column == 0 for z in r), right=sum(z.column > 0 for z in r),
                                  ids=[z.id for z in r]))
    _CACHE[key] = (zones, report)
    cache.parent.mkdir(parents=True, exist_ok=True)
    temp = cache.with_suffix('.' + uuid.uuid4().hex + '.tmp')
    temp.write_text(json.dumps(report, indent=2))
    temp.replace(cache)
    print_report(report)
    return zones, report


def print_report(report):
    print(f"[grid] {report['total_zones']} zones; dimensions_cm={np.array(report['zone_dimensions_m'])*100}; {report['mirror_axis']}", flush=True)
    for r in report['rows']:
        print(f"[grid] row Y={r['grid_y_world_x']:+.3f}m (world X): L={r['left']} C={r['center']} R={r['right']} | {' '.join(r['ids'])}", flush=True)
    print(f"[grid] rejected: {report['rejected']}", flush=True)


def sample_layout(cfg, zones, seed, start_zone=None, target_block=None, distractors=0):
    """Targets occupy distinct zones; optional nuisance blocks use remaining zones."""
    g = settings(cfg)
    if distractors < 0:
        raise ValueError('distractors must be nonnegative')
    rng = np.random.default_rng(seed)
    names = list(cfg['order']) + [f'distractor_{i}' for i in range(distractors)]
    if len(zones) < len(names):
        raise ValueError('Not enough empty zones for requested objects')
    target_block = target_block or cfg['order'][0]
    if target_block not in cfg['order']:
        raise ValueError('target_block must be one of task colours')
    by_id = {z.id: z for z in zones}
    if start_zone is not None and start_zone not in by_id:
        raise ValueError(f'Unknown start zone {start_zone}; valid={list(by_id)}')
    if start_zone:
        names.remove(target_block)
        names.insert(0, target_block)
    for _ in range(500):
        available = list(rng.permutation(len(zones)))
        result = {}
        for name in names:
            if name == target_block and start_zone is not None:
                cell = by_id[start_zone]
                available.remove(zones.index(cell))
            else:
                cell = zones[available.pop()]
            yaw = sample_yaw(cfg, rng)
            c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
            half = np.asarray(cfg['block_size'][:2]) / 2
            extent = np.array([c*half[0]+s*half[1], s*half[0]+c*half[1]])
            limit = np.minimum(g['max_offset'], cell.dimensions / 2 - extent - g['boundary_padding'])
            if np.any(limit < 0):
                break
            xy = np.asarray(cell.center) + rng.uniform(-limit, limit)
            if any(np.linalg.norm(xy - np.array(r['xy'])) < g['min_center_distance'] for r in result.values()):
                break
            result[name] = dict(zone_id=cell.id, xy=xy.tolist(), yaw=float(yaw), extent=extent.tolist())
        if len(result) == len(names):
            return result
    raise RuntimeError('Could not sample separated blocks in available grid; reduce object count or offsets')


def controller_filter(env, zones):
    """Probe actual pickup/align/placement from central hover, isolated from live scene.

This is workspace calibration, NOT dataset collection. Objects are set at reset
for each probe; the subsequent movement and grasp use ordinary physics actions.
"""
    from lerobot.grad_project.simulation.five_block_goal_pair import make_env
    from lerobot.grad_project.simulation.collect_five_block_demos import Collector, DemoFailure
    from lerobot.grad_project.paths import lerobot_root
    cfg = json.loads(json.dumps(env.cfg))
    cfg.update(spawn_mode='continuous', distractor_count=0, show_zone_overlay=False)
    probe = make_env(config_path=cfg, render=False)
    records = []
    passed = set()
    try:
        for zone in zones:
            tests = []
            for yaw in np.deg2rad([cfg['yaw_range_degrees'][0], 0, cfg['yaw_range_degrees'][1]]):
                collector = Collector(probe, 'slot', 0, lerobot_root() / 'var/custom_goal_pair', False)
                # Park unrelated blocks outside the tested approach/placement path.
                for i, name in enumerate(probe.order):
                    xy = zone.center if i == 0 else [.32, -.30 + (i-1) * .15]
                    angle = yaw if i == 0 else 0
                    probe.sim.data.set_joint_qpos(probe.blocks[name].joints[0],
                        np.r_[xy, cfg['table_z'] + probe.half[2] + .001,
                              np.cos(angle/2), 0, 0, np.sin(angle/2)])
                probe.sim.forward()
                collector.obs = probe._get_observations(force_update=True)
                failure = None
                try:
                    collector.move('probe_start', np.r_[probe.center, cfg['table_z'] + .22], DOWN, -1.)
                    collector.run(block_limit=1)
                except DemoFailure as error:
                    failure = str(error)
                tests.append(dict(yaw_degrees=float(np.rad2deg(yaw)), failure=failure))
                if failure:
                    break
            good = all(r['failure'] is None for r in tests)
            if good:
                passed.add((zone.row, zone.column))
            records.append(dict(row=zone.row, column=zone.column, center=zone.center, passed=good, tests=tests))
            print(f'[grid controller] ({zone.row},{zone.column}) {"PASS" if good else tests[-1]["failure"]}', flush=True)
    finally:
        probe.close()
    return passed, records
