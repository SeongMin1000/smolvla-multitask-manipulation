"""Resolve CSV micro-position labels in external-agentview coordinates at reset."""

import numpy as np

from lerobot.grad_project.simulation.grid_zones import settings


DIRECTIONS = {'중앙': (0., 0.), '좌': (-1., 0.), '우': (1., 0.), '상': (0., 1.), '하': (0., -1.)}


def camera_offset(xy, height, camera_pos, camera_rotation, label, distance):
    """Use inverse local projection Jacobian: requested image direction on table XY."""
    if label not in DIRECTIONS or not np.isfinite(distance) or distance <= 0:
        raise ValueError('Invalid micro-position label/distance')
    direction = np.array(DIRECTIONS[label])
    if not np.any(direction):
        return np.zeros(2)
    rot = np.asarray(camera_rotation).reshape(3, 3)
    p = rot.T @ (np.r_[xy, height] - camera_pos)
    depth = -p[2]
    if depth <= 0:
        raise ValueError('Zone lies behind agentview')
    # MuJoCo camera looks along -Z; positive camera Y is image-up after vertical flip.
    jac = np.array([(rot[:, 0][:2] * depth + p[0] * rot[:, 2][:2]) / depth**2,
                    (rot[:, 1][:2] * depth + p[1] * rot[:, 2][:2]) / depth**2])
    vector = np.linalg.solve(jac, direction)
    return vector / np.linalg.norm(vector) * distance


def validate_layout(cfg, zones, layout):
    """Enforce footprints and collisions independently of optional center spacing."""
    if set(layout) != set(cfg['order']):
        raise ValueError('Layout must contain exactly the five colors')
    by_id = {z.id: z for z in zones}
    if len({r['zone_id'] for r in layout.values()}) != 5:
        raise ValueError('Duplicate source zone')
    g = settings(cfg)
    positions = []
    for color, r in layout.items():
        cell = by_id[r['zone_id']]
        xy, yaw = np.array(r['xy']), float(r['yaw'])
        if xy.shape != (2,) or not np.isfinite(xy).all() or not np.isfinite(yaw):
            raise ValueError('Nonfinite or malformed layout')
        lo, hi = np.deg2rad(cfg['yaw_range_degrees'])
        if not lo - 1e-10 <= yaw <= hi + 1e-10:
            raise ValueError('Yaw outside configured range')
        c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
        extent = np.array([[c, s], [s, c]]) @ (np.array(cfg['block_size'][:2]) / 2)
        if np.any(np.abs(xy - cell.center) > g['max_offset'] + 1e-10):
            raise ValueError('Micro offset exceeds configured spawn envelope')
        if np.any(np.abs(xy - cell.center) + extent + g['boundary_padding'] > cell.dimensions / 2 + 1e-10):
            raise ValueError(f'{color}: rotated footprint outside {cell.id}')
        exclusion = np.array(cfg['target_inner_size']) / 2 + cfg['target_border_width'] + g['target_clearance']
        if np.all(np.abs(xy - cfg['target_center']) < exclusion + extent):
            raise ValueError(f'{color}: target area intrusion')
        axes = np.array([[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]])
        half = np.array(cfg['block_size'][:2]) / 2
        for other, point, other_axes in positions:
            separating = False
            for axis in np.vstack([axes, other_axes]):
                radius = np.abs(axes @ axis) @ half + np.abs(other_axes @ axis) @ half
                if abs((xy - point) @ axis) >= radius - 1e-10:
                    separating = True
                    break
            if not separating:
                raise ValueError(f'{other}/{color}: physical block footprints overlap')
            distance = np.linalg.norm(xy - point)
            if distance + 1e-10 < g['min_center_distance']:
                raise ValueError(f'{other}/{color}: center distance {distance * 1000:.2f}mm '
                                 f'< {g["min_center_distance"] * 1000:.2f}mm')
        positions.append((color, xy, axes))


def resolve_plan(env, rows, seed, micro_mm=2.):
    """Keep CSV zones/order/labels exact; random yaw stays reproducible per attempt."""
    if len(rows) != 5 or [r[2] for r in rows] != list(range(1, 6)):
        raise ValueError('An episode needs five ordered rows')
    color_order = [r[3].lower() for r in rows]
    if sorted(color_order) != sorted(env.cfg['order']):
        raise ValueError('Invalid scenario colors')
    if env.cfg.get('scenario_order_mode') == 'fixed' and color_order != env.cfg['order']:
        raise ValueError('Current scene requires fixed red/yellow/wood/green/blue order')
    expected = 'Task 1' if env.task_name == 'slot' else 'Task 2'
    if any(r[1] != expected or r[0] != rows[0][0] for r in rows):
        raise ValueError('Mixed task/episode rows')
    cid = env.sim.model.camera_name2id('agentview')
    cp = env.sim.data.cam_xpos[cid].copy()
    cr = env.sim.data.cam_xmat[cid].reshape(3, 3).copy()
    zones = {z.id: z for z in env.zones}
    rng = np.random.default_rng(seed)
    layout = {}
    for row in rows:
        color, zone_id, label = row[3].lower(), row[4], row[5]
        z = zones[zone_id]
        offset = camera_offset(z.center, env.cfg['table_z'] + env.half[2], cp, cr, label, micro_mm / 1000)
        yaw = float(np.deg2rad(rng.uniform(*env.cfg['yaw_range_degrees'])))
        c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
        extent = np.array([[c, s], [s, c]]) @ env.half[:2]
        layout[color] = dict(zone_id=zone_id, xy=(np.array(z.center) + offset).tolist(),
                             yaw=yaw, extent=extent.tolist(), micro_position=label,
                             offset_xy_m=offset.tolist())
    validate_layout(env.cfg, env.zones, layout)
    colors = ', '.join('wooden' if c == 'wood' else c for c in color_order)
    prompt = (f'Place the {colors} blocks in their fixed color-specific slots without overlap, in that order.'
              if env.task_name == 'slot' else
              f'Stack the {colors} blocks at the center of the target area, in that order from bottom to top.')
    return dict(episode=rows[0][0], task=env.task_name, order=color_order, prompt=prompt,
                seed=int(seed), micro_mm=micro_mm, micro_camera='agentview', rows=rows, layout=layout)
