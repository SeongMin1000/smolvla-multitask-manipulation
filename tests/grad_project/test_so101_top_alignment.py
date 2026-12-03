"""Three-variable camera fitting and checker geometry constraints."""

import copy
import json

import numpy as np
import pytest

from lerobot.grad_project.simulation.align_top_camera import Alignment, checker_points, comparison
from lerobot.grad_project.simulation.calibration import project
from lerobot.grad_project.simulation.fit_top_corners import current_camera, landmarks


def load_config():
    from lerobot.grad_project.paths import lerobot_root

    return json.loads((lerobot_root() / "project/config/simulation/so101_dataset_v1.json").read_text())


def test_joint_fit_recovers_forward_height_pitch_from_spread_landmarks():
    pytest.importorskip("cv2")
    cfg = load_config()
    original = copy.deepcopy(cfg)
    model = Alignment(cfg, [])
    values = np.array([.012, .007, 1.3])
    truth = current_camera(model.config(values))
    rows = landmarks(cfg, target_edge="outer")[:4] + checker_points(cfg)[::40]
    for row in rows:
        row["pixel"] = project([row["xyz_m"]], truth)[0].tolist()
    model.points = rows
    result = model.optimize(np.zeros(3))
    np.testing.assert_allclose(result, values, atol=1e-6)
    assert cfg == original
    candidate = model.config(result)
    assert candidate["table"] == original["table"]
    assert candidate["cameras"]["wrist"] == original["cameras"]["wrist"]
    assert candidate["cameras"]["top"]["fovy"] == pytest.approx(original["cameras"]["top"]["fovy"])


def test_checker_points_are_on_exposed_grid():
    cfg = load_config()
    ch = cfg["table"]["checker"]
    x0, x1, y0, y1 = cfg["table"]["paper"]["bounds_m"]
    points = checker_points(cfg)
    assert points
    for row in points:
        x, y, _ = row["xyz_m"]
        assert not (x0 <= x <= x1 and y0 <= y <= y1)
        assert (x - ch["origin_x_m"]) / ch["square_m"] == pytest.approx(round((x - ch["origin_x_m"]) / ch["square_m"]))
        assert (y - ch["origin_y_m"]) / ch["square_m"] == pytest.approx(round((y - ch["origin_y_m"]) / ch["square_m"]))


def test_bottom_comparison_preserves_two_axis_scale():
    pytest.importorskip("cv2")
    real = np.zeros((480, 640, 3), dtype=np.uint8)
    real[450, 10] = [1, 2, 3]
    sim = real.copy()
    canvas = comparison(real, sim)
    np.testing.assert_array_equal(canvas[600:602, 20:22], np.tile([1, 2, 3], (2, 2, 1)))


def test_overlay_opacity_endpoints_and_weight():
    pytest.importorskip("cv2")
    real = np.full((480, 640, 3), 200, dtype=np.uint8)
    sim = np.full_like(real, 100)
    for opacity, expected in ((0, 100), (.3, 130), (1, 200)):
        canvas = comparison(real, sim, True, opacity)
        np.testing.assert_array_equal(canvas[100, 800], [expected] * 3)
        np.testing.assert_array_equal(canvas[100, 100], [200] * 3)
