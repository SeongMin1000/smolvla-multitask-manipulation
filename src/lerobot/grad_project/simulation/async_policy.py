"""Simulation-clock emulation of the local asynchronous client/server queues.

No sockets or hardware. Response delay is a lumped server/transport assumption,
not a measured reconstruction of the old network. The viewer also waits for the
real background GPU future, while continuing physics. Offline callers may use
an already-completed future to reproduce a fixed simulated response delay.
"""

from __future__ import annotations

import math
from concurrent.futures import Future

import numpy as np

from lerobot.grad_project.simulation.live_policy import PROMPTS, LiveRollout


class OfflinePolicyWorker:
    """Compute immediately in wall time; the rollout delays simulated delivery.

    This permits deterministic, faster-than-real-time latency experiments.
    Use PolicyWorker instead in the interactive viewer for real GPU concurrency.
    """

    def __init__(self, predictor):
        self.predictor = predictor
        self.loading = Future()
        self.loading.set_result(None)

    def request(self, observation, restart=False):
        future = Future()
        try:
            if restart:
                self.predictor.reset()
            future.set_result(self.predictor(observation))
        except Exception as exc:
            future.set_exception(exc)
        return future


class AsyncLiveRollout(LiveRollout):
    """50-action queues, latest-only replacement, and a one-slot server mailbox.

    Mirrors RobotClient's remaining-queue threshold, latest-action timestamp,
    stale-action rejection, and PolicyServer's duplicate/joint-distance filter.
    Processing plus transport takes at least ``latency_ms`` from server start;
    mailbox waiting adds to observation age. Delivery is quantized to 30Hz.
    """

    def __init__(self, env, worker, task=2, seconds=300, threshold=0.8, latency_ms=120):
        if not math.isfinite(threshold) or not 0 <= threshold <= 1:
            raise ValueError("Remaining-queue threshold must be in [0,1]")
        if not math.isfinite(latency_ms) or not 0 <= latency_ms <= 10000:
            raise ValueError("Response delay must be in [0,10000]ms")
        super().__init__(env, worker, task=task, seconds=seconds)
        self.threshold = threshold
        self.latency_ms = latency_ms
        self.delay_steps = math.ceil(latency_ms * 30 / 1000 - 1e-12)
        self.events = []
        self.queue = {}
        self.mailbox = None
        self.latest_action = -1
        self.predicted = set()
        self.last_observation_state = None
        self.last_command = env.state().copy()
        self.must_go = True
        self.restart_noise = True
        self.request_count = 0
        self.last_tick = None

    def invalidate(self):
        super().invalidate()
        self.queue.clear()
        self.mailbox = None
        self.predicted.clear()
        self.last_observation_state = None
        self.must_go = True

    def reset(self, task=None):
        super().reset(task)
        self.latest_action = -1
        self.last_command = self.env.state().copy()
        self.restart_noise = True
        self.request_count = 0
        self.events.clear()
        self.last_tick = None

    def _capture(self):
        if len(self.queue) / 50 > self.threshold:
            return
        stamp = max(self.latest_action, 0)
        force = self.must_go and not self.queue
        state = self.env.state().copy()
        # Same strict L2<1 native joint-unit filter as observations_similar.
        if not force and self.last_observation_state is not None:
            if stamp in self.predicted or np.linalg.norm(state - self.last_observation_state) < 1:
                return
        observation = self.env.observation(PROMPTS[self.task - 1])
        self.events.append(
            dict(
                event="capture",
                step=self.steps,
                stamp=stamp,
                remaining=len(self.queue),
                forced=force,
                replaces_mailbox=self.mailbox is not None,
            )
        )
        self.mailbox = dict(observation=observation, stamp=stamp, capture_step=self.steps)
        if force:
            self.must_go = False

    def _start_prediction(self):
        if self.pending is not None or self.mailbox is None:
            return
        packet, self.mailbox = self.mailbox, None
        future = self.worker.request(packet["observation"], restart=self.restart_noise)
        self.restart_noise = False
        self.predicted.add(packet["stamp"])
        self.last_observation_state = packet["observation"]["observation.state"].copy()
        # Keep the parent's (generation,future) structure for cancellation.
        self.pending = (self.generation, future)
        self.packet = {**packet, "start_step": self.steps, "request": self.request_count}
        self.request_count += 1
        self.events.append(
            {k: v for k, v in {**self.packet, "event": "predict"}.items() if k != "observation"}
        )

    def _receive(self):
        if self.pending is None:
            return
        generation, future = self.pending
        if generation != self.generation:
            if future.done():
                self.pending = None
            return
        if self.steps - self.packet["start_step"] < self.delay_steps or not future.done():
            return
        chunk = np.asarray(future.result(), dtype=np.float64)
        if chunk.shape != (50, 6) or not np.isfinite(chunk).all():
            raise ValueError("Expected50finite six-dimensional commands")
        stamp = self.packet["stamp"]
        # Incoming timestamps begin at the LAST executed action (as in the
        # local server), not at the next action. Drop <=latest_action exactly.
        replacement = {
            stamp + i: action.copy()
            for i, action in enumerate(chunk)
            if stamp + i > self.latest_action
        }
        self.events.append(
            dict(
                event="receive",
                step=self.steps,
                request=self.packet["request"],
                stamp=stamp,
                latest_action=self.latest_action,
                discarded=50 - len(replacement),
                remaining=len(replacement),
                response_steps=self.steps - self.packet["start_step"],
                observation_age_steps=self.steps - self.packet["capture_step"],
            )
        )
        self.queue = replacement
        self.must_go = True
        self.pending = None

    def tick(self):
        if not self.playing:
            return
        if self.steps >= self.limit:
            self.playing = False
            self.status = "Time limit reached | R: reset"
            return
        try:
            if self.worker.loading is None:
                self.status = "F5: load575 | F6: load865"
                return
            if not self.worker.loading.done():
                self.status = "Loading model; physics paused"
                return
            self.worker.loading.result()
            self._receive()
            self._start_prediction()
            if self.steps == 0 and self.pending is None:
                self._capture()
                self._start_prediction()
            action_id = None
            if self.queue:
                action_id = min(self.queue)
                self.last_command = self.queue.pop(action_id)
                self.latest_action = action_id
            # Empty queue means hold the last target, NOT frozen physics.
            self.env.step(self.last_command)
            self.last_tick = dict(
                step=self.steps,
                action_id=action_id,
                held=action_id is None,
                remaining=len(self.queue),
                pending=self.pending is not None,
            )
            self.steps += 1
            self._capture()
            self._start_prediction()
            motion = "hold" if action_id is None else "run"
            self.status = f"Async latest_only | queue {len(self.queue)}/50 | {motion}"
        except Exception as exc:
            self.playing = False
            self.invalidate()
            self.status = f"ERROR: {exc}"
            print(self.status, flush=True)
