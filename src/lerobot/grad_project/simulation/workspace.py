"""Measured checkerboard under a visual paper sheet; all lengths in metres."""

from __future__ import annotations

import xml.etree.ElementTree as ET

import numpy as np


def measured_bounds(table):
    """The datum ends at the WHITE inner edge; name the source board edge explicitly."""
    center = np.array(table["target_center_m"], dtype=float)
    checker = table["checker"]
    edge = table.get("target_datum_edge", "front")
    if edge == "robot_side":
        back = center[0] - table["target_width_m"] / 2 - table["target_inner_edge_distance_m"]
        front = back + checker["depth_m"]
    elif edge == "front":
        front = (
            center[0]
            + table["target_width_m"] / 2
            + table.get("target_inner_edge_distance_m", table.get("target_inner_edge_to_front_m"))
        )
        back = front - checker["depth_m"]
    else:
        raise ValueError(f"Unknown board datum edge: {edge}")
    cy = table["board_center_y_m"]
    return back, front, cy - checker["width_m"] / 2, cy + checker["width_m"] / 2


def add_workspace(world, table, materials):
    """Paper/paint are visual overlays; one shared, flat support with mount clearance."""
    from lerobot.grad_project.simulation.scene import numbers

    back, front, left, right = measured_bounds(table)
    z = table["height_m"]

    def box(name, bounds, material, top, thickness, collision=False):
        x0, x1, y0, y1 = bounds
        if x1 <= x0 or y1 <= y0:
            return
        ET.SubElement(
            world,
            "geom",
            name=name,
            type="box",
            pos=numbers([(x0 + x1) / 2, (y0 + y1) / 2, top - thickness / 2]),
            size=numbers([(x1 - x0) / 2, (y1 - y0) / 2, thickness / 2]),
            material=material,
            contype="1" if collision else "0",
            conaffinity="1" if collision else "0",
            group="3" if collision else "0",
            friction="1 .01 .001",
        )

    white = "checker_white" if "checker_white" in materials else "board"
    black = "checker_black" if "checker_black" in materials else "border"
    box("checker_base", (back, front, left, right), white, z, 0.012)
    checker = table["checker"]
    square = checker["square_m"]
    if square <= 0:
        raise ValueError("Checker square must be positive")
    # Clip final cells to the measured board extent, never enlarge the board.
    origin_x = checker.get("origin_x_m", back)
    origin_y = checker.get("origin_y_m", left)
    first_row = int(np.floor((back - origin_x) / square + 1e-10))
    last_row = int(np.ceil((front - origin_x) / square - 1e-10))
    first_column = int(np.floor((left - origin_y) / square + 1e-10))
    last_column = int(np.ceil((right - origin_y) / square - 1e-10))
    phase = checker.get("phase", 0)
    for i in range(first_row, last_row):
        for j in range(first_column, last_column):
            if (i + j + phase) % 2:
                continue
            box(
                f"checker_{i}_{j}",
                (
                    max(back, origin_x + i * square),
                    min(front, origin_x + (i + 1) * square),
                    max(left, origin_y + j * square),
                    min(right, origin_y + (j + 1) * square),
                ),
                black,
                z + 0.00004,
                0.00004,
            )
    paper = table["paper"]
    bounds = paper["bounds_m"]
    if not (back <= bounds[0] < bounds[1] <= front and left <= bounds[2] < bounds[3] <= right):
        raise ValueError("Paper must lie on the measured checkerboard")
    box("table", bounds, "board", z + 0.0001, 0.00004)
    # Fixed CAD base is not a free body; exempt its embedded mount footprint from
    # contact rather than deleting support across the entire rear workspace.
    x0, x1, y0, y1 = table.get("mount_contact_clearance_m", [-0.08, 0.075, -0.065, 0.065])
    regions = [
        ("table_collision", (max(back, x1), front, left, right)),
        ("table_collision_rear", (back, min(front, x0), left, right)),
        ("table_collision_left", (max(back, x0), min(front, x1), left, min(right, y0))),
        ("table_collision_right", (max(back, x0), min(front, x1), max(left, y1), right)),
    ]
    for name, bounds in regions:
        box(name, bounds, "board", z, 0.012, collision=True)
