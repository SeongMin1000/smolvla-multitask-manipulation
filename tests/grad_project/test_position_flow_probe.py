"""Passive native tracing, arithmetic precision and episode-weighting guards."""

from types import SimpleNamespace

import pandas as pd
import pytest
import torch

from lerobot.grad_project.tools.position_flow_probe import NativeTrace, aggregate


class DummyFlow:
    config = SimpleNamespace(num_steps=10)

    def denoise_step(self, x_t, timestep, **_kwargs):
        return (x_t * timestep[:, None, None] + 0.37).to(torch.bfloat16)

    def generate(self, noise):
        x = noise
        for i in range(10):
            t = torch.full((len(noise),), 1 - i / 10)
            x = x + (-0.1) * self.denoise_step(x_t=x, timestep=t, prefix_pad_masks=None, past_key_values=None)
        return x


def test_trace_leaves_native_generation_and_last_update_unchanged():
    flow = DummyFlow()
    noise = torch.randn(2, 50, 6)
    expected = flow.generate(noise)
    original = flow.denoise_step
    with NativeTrace(flow) as trace:
        actual = flow.generate(noise)
    assert flow.denoise_step == original
    assert len(trace.records) == 10
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(trace.records[-1]["next_x"], actual, rtol=0, atol=0)
    assert trace.records[0]["velocity_dtype"] == "torch.bfloat16"


def test_trace_restores_method_even_on_failure():
    flow = DummyFlow()
    original = flow.denoise_step
    with pytest.raises(RuntimeError), NativeTrace(flow):
        raise RuntimeError("simulated failure")
    assert flow.denoise_step == original


def test_fp32_clean_estimate_need_not_equal_native_bf16_scaled_update():
    # The last Euler step is x + BF16(-.1*v), whereas the clean estimate
    # explicitly evaluates x - FP32(.1*v). They must not be conflated.
    x = torch.tensor([[[0.13]]], dtype=torch.float32)
    v = torch.tensor([[[0.37]]], dtype=torch.bfloat16)
    native = x + (-0.1) * v
    estimate = x - 0.1 * v.float()
    assert native.dtype == estimate.dtype == torch.float32
    assert not torch.equal(native, estimate)


def test_scene_count_does_not_overweight_an_episode_or_color():
    common = {
        "model": "OFF",
        "partition": "heldout",
        "source": "original",
        "task": "Task2",
        "protocol": "dense",
        "window": "50",
        "path": "generation",
        "stage": 10,
    }
    rows = []
    for color, episode, count, value in [("Red", 1, 10, 0.0), ("Red", 2, 1, 20.0), ("Blue", 3, 1, 30.0)]:
        for _ in range(count):
            rows.append(
                dict(
                    **common,
                    color=color,
                    episode=episode,
                    planar_rmse_mm=value,
                    planar_mse_mm2=value**2,
                    position_loss=value**2 / 100,
                    positive_toward_mm=value,
                    signed_toward_mm=value,
                )
            )
    episode, colors, macro = aggregate(pd.DataFrame(rows))
    assert len(episode) == 3
    assert colors[colors.color == "Red"].planar_rmse_mm.iloc[0] == 10
    assert macro.planar_rmse_mm.iloc[0] == 20
