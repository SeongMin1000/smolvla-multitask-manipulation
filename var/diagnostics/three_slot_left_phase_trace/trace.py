"""Reproduce the native left rollouts and record contact and position after each control step."""
import csv
import gzip
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from lerobot.grad_project.simulation.panda_three_slots import RolloutLog, ThreeSlots, expert, layouts
from lerobot.grad_project.simulation.three_slot_experiment import evaluate_checkpoint

HERE = Path(__file__).resolve().parent
RUNS = Path("var/custom_goal_pair")
MODELS = {"single": "three_slot_single_left_30k_seed42", "joint": "three_slot_off_30000"}


class TracedSlots(ThreeSlots):
    tracker = None

    def start(self):
        self.tracker = None
        obs = super().start()
        self.tracker = RolloutLog(self, "left")
        self.frames = []
        self.record()
        return obs

    def record(self, grip_command=None):
        pos = self.position()
        hand = self.sim.data.site_xpos[self.robots[0].eef_site_id]
        gripper = self.robots[0].gripper
        row = dict(step=self.tracker.steps,
                   gripper_command=grip_command,
                   grasp=int(self._check_grasp(gripper, self.block)),
                   touch=int(self.check_contact(gripper, self.block)),
                   table=int(self.check_contact(self.block, "table_collision")),
                   lifted=int(self.tracker.lifted),
                   cell=self.tracker.last_cell or "", stable=self.tracker.stable,
                   goal_x=self.targets[0,0]*1000, goal_y=self.targets[0,1]*1000,
                   home_distance=np.linalg.norm(hand-self.home)*1000)
        for label, arr in (("block",pos),("hand",hand)):
            for axis, value in zip("xyz", arr - [0,0,self.board], strict=True):
                row[f"{label}_{axis}"] = 1000 * value
        self.frames.append(row)

    def step(self, action):
        result = super().step(action)
        if self.tracker is not None:
            self.tracker.update()
            self.record(float(action[-1]))
        return result


def save(path, rows):
    with gzip.open(path, "xt", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def main():
    torch.set_num_threads(2)
    args = SimpleNamespace(device="cuda", output=HERE, layouts=25, offset=5,
                           image_size=512, horizon=500, replan=10)
    traces = HERE / "frames"
    traces.mkdir(exist_ok=True)
    for label, name in MODELS.items():
        def on_episode(row, env):
            assert row["steps"] + 1 == len(env.frames)
            save(traces / f"{label}_{row['layout_id']:02d}.csv.gz", env.frames)
        evaluate_checkpoint(args, label, RUNS / name / "checkpoints/030000",
                            select_episode=lambda i, task: task == "left",
                            make_env=TracedSlots, on_episode=on_episode)
    for lid, layout in layouts("eval", 25, 5):
        env = TracedSlots(layout, render=False)
        try:
            env.start()
            for phase, action in expert(env, "left"):
                env.frames[-1]["next_phase"] = phase
                env.step(action)
            env.frames[-1]["next_phase"] = ""
            assert env.tracker.result()["success"]
            save(traces / f"expert_{lid:02d}.csv.gz", env.frames)
        finally:
            env.close()


if __name__ == "__main__":
    main()
