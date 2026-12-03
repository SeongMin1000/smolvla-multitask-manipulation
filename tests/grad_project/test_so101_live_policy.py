"""Live policy lifecycle: feedback timing, pause, stale futures and worker ordering."""

from concurrent.futures import Future
from threading import get_ident

import numpy as np
import pytest

from lerobot.grad_project.simulation.live_policy import PROMPTS, LiveRollout


class World:
    def __init__(self):
        self.state = np.zeros(6)
        self.commands = []

    def reset(self):
        self.state = np.zeros(6)

    def observation(self, task):
        return {"state": self.state.copy(), "task": task}

    def step(self, command):
        self.commands.append(command.copy())
        self.state = command.copy()


class Worker:
    def __init__(self):
        self.loading = Future()
        self.loading.set_result(None)
        self.requests = []

    def request(self, observation, restart=False):
        future = Future()
        # Simulate inference which cannot be cancelled once started.
        future.set_running_or_notify_cancel()
        self.requests.append((observation, restart, future))
        return future

    def complete(self, value=1):
        self.requests[-1][2].set_result(np.full((50, 6), value))


def test_waiting_and_paused_frames_do_not_advance_physics_and_refresh_uses_feedback():
    env, worker = World(), Worker()
    live = LiveRollout(env, worker, refresh=2)
    live.playing = True
    live.tick()
    live.tick()
    assert not env.commands and len(worker.requests) == 1
    worker.complete(3)
    live.playing = False
    live.tick()
    assert not env.commands
    live.playing = True
    live.tick()
    live.tick()
    assert len(env.commands) == 2
    live.tick()
    np.testing.assert_array_equal(worker.requests[-1][0]["state"], np.full(6, 3))
    assert [r[1] for r in worker.requests] == [True, False]
    assert live.steps == 2


def test_reset_and_task_change_reject_inflight_result_and_restart_noise():
    env, worker = World(), Worker()
    live = LiveRollout(env, worker)
    live.playing = True
    live.tick()
    live.reset(task=1)
    worker.complete(99)
    live.playing = True
    live.tick()
    assert not env.commands
    assert len(worker.requests) == 2
    assert worker.requests[-1][0]["task"] == PROMPTS[0]
    assert worker.requests[-1][1] is True
    worker.complete(2)
    live.tick()
    np.testing.assert_array_equal(env.commands[-1], np.full(6, 2))


def test_camera_change_discards_remaining_chunk_without_resetting_world():
    env, worker = World(), Worker()
    live = LiveRollout(env, worker)
    live.playing = True
    live.tick()
    worker.complete(5)
    live.tick()
    live.playing = False
    live.invalidate()
    live.playing = True
    live.tick()
    assert len(env.commands) == 1
    np.testing.assert_array_equal(worker.requests[-1][0]["state"], np.full(6, 5))
    assert worker.requests[-1][1] is False


@pytest.mark.parametrize("result", [np.full((50, 6), np.nan), np.zeros((50, 5))])
def test_invalid_policy_output_stops_without_movement(result):
    env, worker = World(), Worker()
    live = LiveRollout(env, worker)
    live.playing = True
    live.tick()
    worker.requests[-1][2].set_result(result)
    live.tick()
    assert not live.playing and not env.commands
    assert "ERROR" in live.status


def test_loading_error_and_time_limit_do_not_send_extra_command():
    env, worker = World(), Worker()
    live = LiveRollout(env, worker, seconds=1 / 30)
    worker.loading = Future()
    live.playing = True
    live.tick()
    assert not worker.requests
    worker.loading.set_result(None)
    live.tick()
    worker.complete(7)
    live.tick()
    live.tick()
    assert live.steps == 1 and len(env.commands) == 1 and not live.playing
    worker.loading = Future()
    worker.loading.set_exception(RuntimeError("load failed"))
    live.reset()
    live.playing = True
    live.tick()
    assert not live.playing and "load failed" in live.status


def test_worker_serializes_load_reset_and_predict_on_background_thread(monkeypatch, tmp_path):
    from lerobot.grad_project.simulation import live_policy

    events = []

    class Predictor:
        def __init__(self, plan):
            events.append(("load", get_ident(), plan))

        def reset(self):
            events.append(("reset", get_ident()))

        def __call__(self, observation):
            events.append(("predict", get_ident(), observation))
            return np.zeros((50, 6))

    monkeypatch.setattr(live_policy, "model_path", lambda _: tmp_path)
    monkeypatch.setattr(live_policy, "NativePredictor", Predictor)
    worker = live_policy.PolicyWorker()
    try:
        plan = worker.load("865")
        future = worker.request({"task": "T2"}, restart=True)
        assert future.result(timeout=5).shape == (50, 6)
        assert [e[0] for e in events] == ["load", "reset", "predict"]
        assert len({e[1] for e in events}) == 1 and events[0][1] != get_ident()
        assert plan["parent"] == plan["processor"] == str(tmp_path)
    finally:
        worker.close()
