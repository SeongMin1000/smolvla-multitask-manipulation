"""Block spawn-angle conventions shared by random layouts and CSV scenarios."""

import numpy as np


def yaw_choices(cfg):
    values = cfg.get('yaw_choices_degrees')
    if values is None:
        return None
    values = np.asarray(values, dtype=float)
    if values.ndim != 1 or not len(values) or not np.isfinite(values).all():
        raise ValueError('yaw_choices_degrees must be a finite nonempty list')
    if len(np.unique(values)) != len(values):
        raise ValueError('Duplicate yaw choices')
    return values


def sample_yaw(cfg, rng):
    choices = yaw_choices(cfg)
    degrees = rng.choice(choices) if choices is not None else rng.uniform(*cfg['yaw_range_degrees'])
    return float(np.deg2rad(degrees))


def valid_yaw(cfg, yaw):
    if not np.isfinite(yaw):
        return False
    choices = yaw_choices(cfg)
    if choices is not None:
        return bool(np.any(np.isclose(np.rad2deg(yaw), choices, rtol=0, atol=1e-8)))
    lo, hi = np.deg2rad(cfg['yaw_range_degrees'])
    return bool(lo-1e-10 <= yaw <= hi+1e-10)


def nearest_square_turn(angle):
    """Nearest face-equivalent turn in [-45,45] deg, choosing +45 at ties."""
    turn = (angle + np.pi/4) % (np.pi/2) - np.pi/4
    return np.pi/4 if np.isclose(turn, -np.pi/4, rtol=0, atol=1e-10) else turn
