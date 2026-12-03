"""Re-film the original 30k final-test failures through the production evaluation loop."""
import csv
import json
import os
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace

import numpy as np
import torch

from lerobot.grad_project.simulation import three_slot_experiment as experiment
from lerobot.grad_project.simulation.panda_three_slots import ThreeSlots

EXPERIMENT = Path(__file__).resolve().parent
RUN = EXPERIMENT / "model"
OUT = Path("var/sim/so101_replay_grasp_audit_20261123/site/three-slot-30k/corl-failures").resolve()
BASE = Path("var/custom_goal_pair/three_slot_off_30000/final_test/episodes.csv")
CLIPS = OUT / "media"
AUDIT = EXPERIMENT / "failure_video_audit.json"
def read_rows(path):
    with path.open() as stream:
        return {(int(r["layout_id"]), r["task"]): r for r in csv.DictReader(stream)}

class Recorded(ThreeSlots):
    def start(self):
        self.states = None
        obs = super().start()
        self.counter = 0
        self.states = [self.sim.get_state()]
        return obs

    def step(self, action):
        result = super().step(action)
        if getattr(self, "states", None) is not None:
            self.counter += 1
            if self.counter % 2 == 0:
                self.states.append(self.sim.get_state())
        return result

    def encode(self, filename):
        if self.counter % 2:
            self.states.append(self.sim.get_state())
        temporary = filename.with_suffix(".writing.mp4")
        command = ["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24",
                   "-s", "1024x512", "-r", "10", "-i", "-", "-an", "-c:v", "libx264",
                   "-threads", "2", "-preset", "veryfast", "-crf", "18", "-pix_fmt", "yuv420p",
                   "-movflags", "+faststart", str(temporary)]
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            try:
                for state in self.states:
                    self.sim.set_state(state)
                    self.sim.forward()
                    encoder.stdin.write(np.concatenate(self.images(), axis=1).tobytes())
            finally:
                encoder.stdin.close()
            if encoder.wait():
                raise RuntimeError(f"Could not encode {filename}")
        temporary.replace(filename)

def atomic_write(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(value, encoding="utf-8")
    temporary.replace(path)

def main():
    torch.set_num_threads(2)
    # Leave GPU memory to the concurrently running training job.
    torch.cuda.set_per_process_memory_fraction(0.15)
    originals = read_rows(RUN / "final_test/episodes.csv")
    baseline = read_rows(BASE)
    cases = {key: row for key,row in originals.items() if row["success"] == "False"}
    assert len(originals) == 75 and len(cases) == 29
    records = json.loads(AUDIT.read_text()) if AUDIT.exists() else {}
    def publish():
        atomic_write(AUDIT, json.dumps(records, indent=2))
        available = [r for r in records.values() if r.get("src")]
        atomic_write(OUT / "episodes.js", "window.clips = " + json.dumps(available) + ";\n")
    def complete(result, env):
        key = result["layout_id"], result["task"]
        row = cases[key]
        control = baseline[key]
        identifier = f"{key[0]:02d}-{key[1]}"
        matches = result["initial_sha256"] == row["initial_sha256"] == control["initial_sha256"]
        if not matches or result["seed"] != int(row["seed"]):
            raise RuntimeError(f"Unpaired initial scene or seed for {identifier}")
        delta = float(np.linalg.norm(np.asarray(result["final_xyz"]) - json.loads(row["final_xyz"])) * 1000)
        record = dict(id=identifier, layout=key[0], task=key[1], original=row["failure"],
                      failure=result["failure"], xy=float(result["xy_error_mm"]), lateral=float(result["lateral_mm"]),
                      original_xy=float(row["xy_error_mm"]), delta_mm=delta, steps=result["steps"],
                      seed=result["seed"], initial_sha256=result["initial_sha256"],
                      originally_placed=row["placed"]=="True", placed=bool(result["placed"]),
                      baseline_success=control["success"]=="True", frames=len(env.states))
        if not result["success"]:
            movie = CLIPS / (identifier + ".mp4")
            env.encode(movie)
            record["src"] = "media/" + movie.name
        records[identifier] = record
        publish()
        print(f"{len(records)}/{len(cases)} {identifier}: {row['failure']} -> {result['failure']}, {delta:.4f} mm", flush=True)
    publish()
    pending = {k for k in cases if f"{k[0]:02d}-{k[1]}" not in records}
    if not pending:
        return
    with TemporaryDirectory(dir=EXPERIMENT) as temporary:
        args = SimpleNamespace(device="cuda", output=Path(temporary), layouts=25, offset=5,
                               image_size=512, horizon=500, replan=10)
        experiment.evaluate_checkpoint(args, "filmed", RUN/"checkpoints/030000",
                                       select_episode=lambda i, s: (i, s) in pending,
                                       make_env=Recorded, on_episode=complete)
if __name__=="__main__":
    main()
