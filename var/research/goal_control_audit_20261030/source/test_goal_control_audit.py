"""Independent metric direction, non-circular ranking and nominal joint-control checks."""

import numpy as np
import pytest

from lerobot.grad_project.tools.goal_control_audit import ranking_auc, score_positions, solve_joint_offsets


def test_rank_excludes_self_and_gives_half_credit_ties():
    assert ranking_auc([1, 2], [3, 4]) == 1
    assert ranking_auc([3, 4], [1, 2]) == 0
    assert ranking_auc([2], [2]) == 0.5
    assert ranking_auc([0, 4], [1, 3]) == 0.5
    with pytest.raises(ValueError):
        ranking_auc([], [1])


def test_known_full_and_ramped_cm_bias_in_existing_metrics():
    q = np.zeros((15, 3))
    axis = np.array([1.0, 0, 0])
    normal = np.array([0.0, 0, 1])
    full = q.copy()
    full[:, 0] = 0.02
    measured = score_positions(full, q, axis, normal)
    assert measured["positive_slot_mm"] == pytest.approx(20)
    assert measured["endpoint_planar_mm"] == pytest.approx(20)
    ramp = q.copy()
    ramp[:, 0] = np.linspace(0, 0.02, 15)
    measured = score_positions(ramp, q, axis, normal)
    assert measured["positive_slot_mm"] == pytest.approx(10)
    assert measured["endpoint_planar_mm"] == pytest.approx(20)


def test_perpendicular_error_not_confused_with_slot_projection():
    q = np.zeros((15, 3))
    p = q.copy()
    p[:, 1] = 0.02
    measured = score_positions(p, q, np.array([1.0, 0, 0]), np.array([0.0, 0, 1]))
    assert measured["positive_slot_mm"] == 0
    assert measured["planar_rmse_mm"] == pytest.approx(20)


class LinearFK:
    @staticmethod
    def points(q):
        return np.asarray(q)[:, :3] * 0.01


def test_joint_solver_changes_commands_and_preserves_gripper():
    q = np.zeros((3, 6))
    q[:, 5] = [12, 18, 22]
    target = np.array([[0.01, 0, 0], [0, 0.02, 0], [0, 0, 0.01]])
    result, residual = solve_joint_offsets(LinearFK(), q, target)
    assert residual.max() < 0.00005
    np.testing.assert_array_equal(result[:, 5], q[:, 5])
    assert np.max(np.abs(result[:, :5] - q[:, :5])) > 1
    np.testing.assert_array_equal(q[:, :5], np.zeros((3, 5)))


def test_unachievable_control_is_returned_with_residual_not_hidden():
    q = np.zeros((1, 6))
    result, residual = solve_joint_offsets(LinearFK(), q, np.array([[1.0, 0, 0]]), max_delta=2, iterations=4)
    assert abs(result[0, 0]) <= 2
    assert residual[0] > 0.9
