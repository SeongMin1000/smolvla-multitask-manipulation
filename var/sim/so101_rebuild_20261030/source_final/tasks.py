"""State-based placement checks for the simulator; requires sustained support."""

from __future__ import annotations

import numpy as np

from lerobot.grad_project.simulation.calibration import COLORS


def placement_errors(positions, table_height, task, goals, tolerance_xy=0.015, tolerance_z=0.006):
    """Score all five blocks, not merely one lifted block entering a rectangle.

    This is a geometric necessary condition. The rollout also checks tilt, motion
    and sustained duration. It does not establish actual hardware success.
    """
    if task not in (1, 2):
        raise ValueError("Task must be1 or2")
    rows = {}
    for i, color in enumerate(COLORS):
        goal = np.array(goals[color] if task == 1 else goals["stack"], dtype=float).copy()
        goal[2] = table_height + 0.01 + (0.02 * i if task == 2 else 0)
        error = np.array(positions[color]) - goal
        rows[color] = {
            "planar_mm": float(np.linalg.norm(error[:2]) * 1000),
            "height_mm": float(abs(error[2]) * 1000),
            "position_ok": bool(np.linalg.norm(error[:2]) <= tolerance_xy and abs(error[2]) <= tolerance_z),
        }
    return rows
