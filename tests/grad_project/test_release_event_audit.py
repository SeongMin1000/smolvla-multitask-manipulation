"""Event censoring and target/timing separation, independent of model outputs."""

import numpy as np
import pandas as pd
import pytest

from lerobot.grad_project.tools.release_event_audit import (
    equal_segment_summary,
    opening_event,
    position_metrics,
)


def test_opening_needs_sustained_closed_then_sustained_open():
    assert opening_event([0, 0, 0, 40, 0, 40, 40, 40]) == ("opening", 5)
    assert opening_event([0, 0, 0, 40, 40]) == ("no_confirmed_opening", None)
    assert opening_event([40, 40, 40, 0, 0, 0]) == ("already_open", None)
    assert opening_event([0, 0, 0, 35, 35, 35]) == ("opening", 3)


def test_no_event_and_initial_transition_are_not_fabricated_release():
    assert opening_event(np.zeros(50)) == ("no_confirmed_opening", None)
    assert opening_event([0, 40, 40, 40]) == ("no_confirmed_opening", None)
    assert opening_event([40, 0, 0, 0, 40, 40, 40]) == ("opening", 4)


def test_last47_boundary_cannot_confirm_delayed_opening_inside50():
    at_demo = np.zeros(50)
    at_demo[47:] = 40
    late = np.zeros(50)
    late[48:] = 40
    assert opening_event(at_demo) == ("opening", 47)
    assert opening_event(late) == ("no_confirmed_opening", None)


def test_rejects_nonfinite_and_wrong_shapes():
    for value in [[0, np.nan, 40], np.zeros((4, 2)), [0, 0]]:
        with pytest.raises(ValueError):
            opening_event(value)


def test_goal_event_geometry_preserves_cm_errors_and_signed_direction():
    normal = np.array([0.0, 0, 1])
    axis = np.array([1.0, 0, 0])
    result = position_metrics(np.array([0.02, -0.03, 0.04]), np.zeros(3), axis, normal)
    assert result["planar_mm"] == pytest.approx(np.sqrt(1300))
    assert result["height_mm"] == pytest.approx(40)
    assert result["positive_slot_mm"] == pytest.approx(20)
    reverse = position_metrics(np.array([-0.02, 0, 0]), np.zeros(3), axis, normal)
    assert reverse["signed_slot_mm"] == pytest.approx(-20)
    assert reverse["positive_slot_mm"] == 0


def test_unknown_slot_direction_does_not_remove_planar_error():
    result = position_metrics(np.array([0.02, 0, 0]), np.zeros(3), np.full(3, np.nan), np.array([0.0, 0, 1]))
    assert result["planar_mm"] == 20
    assert np.isnan(result["positive_slot_mm"])


def test_repeated_anchors_and_noise_do_not_reweight_recording_color():
    rows = []
    common = {
        "precision": "native",
        "model": "BASE575",
        "source": "clean",
        "protocol": "dense",
        "threshold": 35,
    }
    for color, ep, count, value in [("Red", 1, 12, 0), ("Red", 2, 1, 20), ("Blue", 3, 1, 30)]:
        rows.extend(dict(**common, color=color, episode=ep, score=value) for _ in range(count))
    _, _, macro = equal_segment_summary(pd.DataFrame(rows), ["score"])
    assert macro.score.iloc[0] == 20
