"""Async timing, existing queue semantics, and stale-result isolation."""

from concurrent.futures import Future
from queue import Queue
from threading import Lock

import numpy as np
import pytest

from lerobot.grad_project.simulation.async_policy import AsyncLiveRollout


class World:
    def __init__(self):
        self.reset()
        self.commands = []

    def reset(self):
        self.position = np.zeros(6, dtype=np.float32)

    def state(self):
        return self.position.copy()

    def observation(self, task):
        return {"observation.state": self.state(), "task": task}

    def step(self, command):
        self.commands.append(command.copy())
        self.position = command.astype(np.float32)


class Worker:
    def __init__(self):
        self.loading = Future()
        self.loading.set_result(None)
        self.requests = []

    def request(self, observation, restart=False):
        future = Future()
        future.set_running_or_notify_cancel()
        self.requests.append((observation, restart, future))
        return future


def chunk(offset=0):
    values = np.zeros((50, 6))
    values[:, 0] = np.arange(50) + offset
    return values


def running():
    env, worker = World(), Worker()
    live = AsyncLiveRollout(env, worker)
    live.playing = True
    live.tick()
    worker.requests[0][2].set_result(chunk())
    return env, worker, live


def test_threshold_is_remaining_40_not_consumed_40_and_physics_continues():
    env, worker, live = running()
    assert live.delay_steps == 4
    for _ in range(3):
        live.tick()
    assert len(env.commands) == 4 and live.latest_action == -1
    for _ in range(10):
        live.tick()
    assert live.latest_action == 9 and len(live.queue) == 40
    assert len(worker.requests) == 2
    np.testing.assert_array_equal(worker.requests[1][0]["observation.state"], chunk()[9])
    capture = [e for e in live.events if e["event"] == "capture" and not e["forced"]][0]
    assert capture["remaining"] == 40
    for _ in range(6):
        live.tick()
    # Real background inference deliberately unfinished: old queue still runs.
    assert live.latest_action == 15 and len(env.commands) == 20
    assert live.mailbox["stamp"] == 15
    assert live.mailbox["observation"]["observation.state"][0] == 15


def test_late_reply_discards_executed_prefix_and_matches_robot_client_latest_only():
    import torch

    from lerobot.async_inference.helpers import TimedAction
    from lerobot.async_inference.robot_client import RobotClient

    _, worker, live = running()
    while live.steps < 20:
        live.tick()
    reference = RobotClient.__new__(RobotClient)
    reference.action_queue_lock = Lock()
    reference.latest_action_lock = Lock()
    reference.latest_action = live.latest_action
    reference.action_queue = Queue()
    for stamp, action in live.queue.items():
        reference.action_queue.put(TimedAction(timestamp=stamp/30, timestep=stamp,
                                               action=torch.tensor(action)))
    stamp = live.packet["stamp"]
    incoming = [TimedAction(timestamp=(stamp+i)/30, timestep=stamp+i, action=torch.tensor(a))
                for i, a in enumerate(chunk(1000))]
    reference._aggregate_action_queues(incoming, lambda old, new: new)
    worker.requests[1][2].set_result(chunk(1000))
    live._receive()
    expected = {a.get_timestep(): a.get_action().numpy() for a in reference.action_queue.queue}
    assert live.queue.keys() == expected.keys()
    for key in expected:
        np.testing.assert_array_equal(live.queue[key], expected[key])
    assert live.events[-1]["discarded"] == 7  # incoming9..15 already executed


def test_pause_and_task_reset_do_not_apply_old_prediction():
    env, worker, live = running()
    live.playing = False
    live.tick()
    assert live.steps == 1
    live.reset(task=1)
    live.playing = True
    live.tick()
    assert live.latest_action == -1 and live.steps == 1
    assert len(worker.requests) == 2 and worker.requests[-1][1] is True
    assert "separately" in worker.requests[-1][0]["task"]
    assert env.state()[0] == 0


def test_empty_queue_holds_target_while_physics_and_time_continue():
    env, worker = World(), Worker()
    live = AsyncLiveRollout(env, worker, seconds=1)
    live.playing = True
    for _ in range(31):
        live.tick()
    assert len(env.commands) == 30 and live.steps == 30
    assert not live.playing and live.latest_action == -1
    assert len(worker.requests) == 1


def test_invalid_chunk_stops_before_next_physics_step():
    env, worker = World(), Worker()
    live = AsyncLiveRollout(env, worker)
    live.playing = True
    live.tick()
    worker.requests[0][2].set_result(np.full((50, 6), np.nan))
    for _ in range(4):
        live.tick()
    assert not live.playing and len(env.commands) == 4
    assert "ERROR" in live.status


def test_camera_invalidation_keeps_task_time_but_rejects_inflight_result():
    _, worker, live = running()
    live.invalidate()
    worker.requests[0][2].result()
    live.tick()
    assert live.steps == 2 and live.latest_action == -1
    assert worker.requests[-1][1] is False


@pytest.mark.parametrize("threshold,delay", [(1.1,120),(-.1,120),(.8,-1),(.8,float("nan"))])
def test_invalid_timing_rejected(threshold, delay):
    with pytest.raises(ValueError):
        AsyncLiveRollout(World(), Worker(), threshold=threshold, latency_ms=delay)
