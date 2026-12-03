"""Recover camera pose from landmarks and distinguish fit/check evidence."""

import copy
import json

import numpy as np
import pytest

from lerobot.grad_project.simulation.calibration import project
from lerobot.grad_project.simulation.fit_top_corners import current_camera, evaluate, fit, landmarks


def config():
    from lerobot.grad_project.paths import lerobot_root

    return json.loads((lerobot_root() / "project/config/simulation/so101_dataset_v1.json").read_text())


def test_recovers_pose_and_checks_points_without_using_them():
    pytest.importorskip("cv2")
    cfg = config()
    truth = copy.deepcopy(cfg)
    truth["cameras"]["top"]["position"][2] += .04
    camera = current_camera(truth)
    rows = landmarks(cfg, "paper")
    for row in rows:
        row["pixel"] = project([row["xyz_m"]], camera)[0].tolist()
    before = copy.deepcopy(cfg)
    recovered, diagnostics = fit(cfg, rows)
    np.testing.assert_allclose(recovered["position"], camera["position"], atol=1e-6)
    assert max(r["after_error_px"] for r in diagnostics) < 1e-4
    assert cfg == before
    rows[4]["pixel"][0] += 20
    same, checks = fit(cfg, rows)
    np.testing.assert_allclose(same["position"], recovered["position"], atol=1e-10)
    assert checks[4]["after_error_px"] == pytest.approx(20, abs=1e-4)


def test_rejects_insufficient_or_collinear_points():
    pytest.importorskip("cv2")
    cfg = config()
    with pytest.raises(ValueError, match="four"):
        fit(cfg, [])
    rows = [{"xyz_m": [i, 0, 0], "pixel": [i, i]} for i in range(4)]
    with pytest.raises(ValueError, match="collinear"):
        fit(cfg, rows)


def test_outer_edge_uses_paint_width_and_recovers_pose():
    pytest.importorskip("cv2")
    cfg = config()
    rows = landmarks(cfg, target_edge="outer")
    corners = np.asarray([r["xyz_m"] for r in rows[:4]])
    np.testing.assert_allclose(np.ptp(corners[:, :2], axis=0), [.14, .24])
    truth = current_camera(cfg)
    for row in rows:
        row["pixel"] = project([row["xyz_m"]], truth)[0].tolist()
    recovered, diagnostics = fit(cfg, rows)
    np.testing.assert_allclose(recovered["position"], truth["position"], atol=1e-6)
    assert max(r["after_error_px"] for r in diagnostics) < 1e-4


def test_evaluate_only_measures_error_without_refitting():
    pytest.importorskip("cv2")
    cfg = config()
    original = copy.deepcopy(cfg)
    camera = current_camera(cfg)
    rows = landmarks(cfg, target_edge="outer")
    expected = project([rows[0]["xyz_m"]], camera)[0]
    rows[0]["pixel"] = (expected - [3, 4]).tolist()
    measured_camera, diagnostics = evaluate(cfg, rows)
    assert len(diagnostics) == 1  # skipped points need no guessed clicks
    assert diagnostics[0]["error_px"] == pytest.approx(5)
    np.testing.assert_allclose(diagnostics[0]["delta_sim_minus_real_px"], [3, 4])
    assert measured_camera == camera
    assert cfg == original
