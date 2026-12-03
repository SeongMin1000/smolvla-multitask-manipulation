import numpy as np
import pytest

from lerobot.grad_project.tools.instruction_loss_probe import comparison, summarize, unique_contexts, windows


def context(**changes):
    return dict(
        dataset="original",
        source="Task1_branch",
        task="Task1",
        protocol="release_chunk",
        episode=19,
        color="Red",
        frame=68,
        release_frame=115,
        start_frame=5,
        horizon=50,
        load_index=946767,
        **changes,
    )


def test_generation_draws_do_not_create_new_observations():
    a, b = dict(context(), noise_draw=0, seed=1), dict(context(), noise_draw=1, seed=2)
    assert len(unique_contexts({"a": [a, b]})) == 1


def test_release_window_is_last15_through_opening_and_excludes_after():
    result = windows(context(), np.ones(50, dtype=bool))
    assert np.array_equal(np.flatnonzero(result["placement_focus"]), np.arange(33, 48))
    assert result["prefix50_clipped"].sum() == 48
    assert "common50_prefix50" not in result
    assert result["all_valid50_diagnostic"].sum() == 50


def test_common50_uses_exactly_same_context_for_all_horizons():
    c = context()
    c["protocol"], c["frame"] = "full_descent_refresh", 30
    result = windows(c, np.ones(50, dtype=bool))
    for h in [5, 15, 30, 40, 50]:
        assert result[f"common50_prefix{h}"].sum() == h


def test_phase_masks_partition_the_valid_short_prefix():
    c = context()
    c.update(protocol="full_descent_refresh", frame=112, start_frame=80)
    result = windows(c, np.ones(50, dtype=bool))
    assert result["placement_focus"].sum() == 4
    assert np.array_equal(result["focus_late"], result["placement_focus"])
    assert not any("early" in name or "middle" in name for name in result)


def test_episode_padding_cannot_enter_the_score():
    c = context()
    c.update(protocol="full_descent_refresh", frame=110)
    valid = np.arange(50) < 3
    assert windows(c, valid)["prefix50_clipped"].sum() == 3


def test_margin_sign_and_symmetric_swap():
    result = comparison(np.array([2.0, 4.0]), np.array([4.0, 2.0]))
    assert np.array_equal(result["loss_delta"], [2.0, -2.0])
    assert np.allclose(result["normalized_margin"], [1 / 3, -1 / 3])
    assert np.array_equal(result["relative_increase_pct"], [100.0, -50.0])
    assert comparison(0.0, 0.0)["normalized_margin"] == 0


@pytest.mark.parametrize("left,right", [(np.array([1, 2]), np.array([1])), (1.0, np.nan), (-1.0, 2.0)])
def test_invalid_losses_rejected(left, right):
    with pytest.raises(ValueError):
        comparison(left, right)


def test_summary_keeps_episode_and_color_weights_instead_of_pooling_draws(tmp_path):
    import pandas as pd

    contexts = [dict(context(), context=i) for i in range(3)]
    for i, c in enumerate(contexts):
        c.update(episode=i, color="Red" if i < 2 else "Blue")
    beta = np.empty((3, 4, 2, 50, 6), dtype=np.float32)
    for i, (correct, wrong) in enumerate([(1, 2), (3, 6), (10, 5)]):
        beta[i, :, 0] = correct
        beta[i, :, 1] = wrong
    fixed = np.repeat(beta, 3, axis=1)
    np.savez_compressed(
        tmp_path / "EXAMPLE_losses.npz",
        valid=np.ones((3, 50), dtype=bool),
        beta_losses=beta,
        beta_contexts=np.arange(3),
        beta_times=np.full((3, 4), 0.5),
        fixed_time_losses=fixed,
        fixed_time_contexts=np.arange(3),
        fixed_time_times=np.tile(np.repeat([0.1, 0.5, 0.9], 4), (3, 1)),
    )
    summarize(tmp_path, contexts, ["EXAMPLE"])
    table = pd.read_csv(tmp_path / "primary_arm_comparison.csv")
    row = table[table.draw_set == "beta4"].iloc[0]
    assert row.correct_loss == 6 and row.wrong_loss == 4.5
    assert row.relative_increase_pct == 25
    assert row.normalized_margin == 0
    assert row.wrong_not_worse_episode == 0.5
