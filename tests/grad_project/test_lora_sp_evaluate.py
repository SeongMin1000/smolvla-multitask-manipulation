import numpy as np
import pytest

from lerobot.grad_project.tools.lora_sp_evaluate import error_metrics, scoring_windows


def test_scoring_never_includes_post_release_and_common50_uses_same_anchors():
    context = {"frame": 10, "release_frame": 49, "protocol": "full_descent_refresh"}
    windows = scoring_windows(context, 50)
    assert windows["prefix50_clipped"] == (0, 40)
    assert not any(name.startswith("common") for name in windows)
    context["release_frame"] = 59
    windows = scoring_windows(context, 50)
    assert windows["common5_before_release"] == (0, 5)
    assert windows["common50_before_release"] == (0, 50)


def test_release_last15_ends_at_recorded_opening():
    windows = scoring_windows({"frame": 10, "release_frame": 57, "protocol": "release_chunk"}, 50)
    assert windows["release_last15"] == (33, 48)
    assert scoring_windows({"frame": 60, "release_frame": 59, "protocol": "release_chunk"}, 50) == {}


def test_direction_distinguishes_slotward_from_perpendicular_and_away_errors():
    error = np.array([[10, 0, 0], [-20, 0, 0], [0, 30, 0]], dtype=float)
    result = error_metrics(error, np.array([1.0, 0, 0]), np.zeros(3))
    assert result["positive"] == 10
    assert result["signed"] == -10
    assert result["peak_toward_mm"] == 10
    assert result["peak_planar_mm"] == 30
    assert result["squared"] == 1400


def test_error_growth_separates_initial_offset_from_subsequent_drift():
    axis = np.array([1.0, 0, 0])
    constant = error_metrics(np.array([[10, 0, 0], [10, 0, 0]]), axis, np.zeros(2))
    growing = error_metrics(np.array([[0, 0, 0], [20, 0, 0]]), axis, np.zeros(2))
    assert constant["positive"] == growing["positive"]
    assert constant["signed_error_growth_mm"] == 0
    assert growing["signed_error_growth_mm"] == 20


def test_undefined_direction_preserves_total_error_without_inventing_zero_bias():
    result = error_metrics(np.array([[3, 4, 0]]), np.full(3, np.nan), np.zeros(1))
    assert result["peak_planar_mm"] == 5
    assert np.isnan(result["positive"])
    with pytest.raises(ValueError, match="unit norm"):
        error_metrics(np.array([[3, 4, 0]]), np.array([2.0, 0, 0]), np.zeros(1))
