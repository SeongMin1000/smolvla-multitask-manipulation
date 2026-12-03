"""Verify alignment, paired inputs, success guards and action-only physics replay."""

import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector
from lerobot.grad_project.simulation.custom_goal_pair import CAMERAS, make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = []
    with h5py.File(args.directory / "attempts.hdf5") as f:
        for name, group in f["data"].items():
            record = json.loads(group.attrs["record"])
            actions = group["actions"][:]
            assert actions.shape == (record["steps"], 7)
            assert np.isfinite(actions).all() and np.max(np.abs(actions)) <= 1
            assert group["states"].shape == (len(actions), 8)
            for camera in CAMERAS:
                assert len(group[f"obs/{camera}_image"]) == len(actions)
            with imageio.get_reader(args.directory / record["video"]) as video:
                decoded_frames = sum(1 for _ in video)
            assert decoded_frames == len(actions)
            env = make_env(record["task"], record["seed"], render=False)
            try:
                obs = env.reset()
                max_error = 0.
                max_obs_error = 0.
                matches = []
                expected_geometry = json.loads(group.attrs["geometry"])
                for t, action in enumerate(actions):
                    max_error = max(max_error, float(np.max(np.abs(
                        env.sim.get_state().flatten() - group["physics"][t]))))
                    max_obs_error = max(max_obs_error, float(np.max(np.abs(
                        state_vector(obs) - group["states"][t]))))
                    obs, _, _, _ = env.step(action)
                    geo = env.geometry()
                    assert geo["slot"] == expected_geometry[t]["slot"]
                    assert geo["stack"] == expected_geometry[t]["stack"]
                    matches.append(geo)
                np.testing.assert_allclose(env.sim.get_state().flatten(), group["final_physics"][:], atol=1e-9, rtol=0)
                assert max_error < 1e-9 and max_obs_error < 1e-7
                assert all(x[record["task"]] for x in matches[-40:]) == record["success"]
                # Negative control after replay: being over a target in midair must
                # not pass. This modified state is not recorded as demonstration.
                joint = env.cubeA.joints[0]
                qpos = env.sim.data.get_joint_qpos(joint).copy()
                qpos[2] += .10
                env.sim.data.set_joint_qpos(joint, qpos)
                env.sim.forward()
                assert not env.geometry()[record["task"]]
            finally:
                env.close()
            rows.append(dict(name=name, replay_physics_max_abs=max_error,
                             pre_action_state_max_abs=max_obs_error,
                             decoded_frames=decoded_frames, unsupported_target_rejected=True))
            print(json.dumps(rows[-1]), flush=True)
        seeds = sorted({json.loads(g.attrs["record"])["seed"] for g in f["data"].values()})
        for seed in seeds:
            a, b = f[f"data/slot_{seed:03d}"], f[f"data/stack_{seed:03d}"]
            for key in ("physics", "states", "actions"):
                np.testing.assert_array_equal(a[key][:200], b[key][:200])
            for camera in CAMERAS:
                np.testing.assert_array_equal(a[f"obs/{camera}_image"][:200],
                                              b[f"obs/{camera}_image"][:200])
            # Prefix includes lift. Actual action divergence begins at transport.
            assert not np.array_equal(a["actions"][200:265], b["actions"][200:265])
        accepted = {s.decode() for s in f["mask/success"][:]}
        assert accepted == {n for n, g in f["data"].items() if json.loads(g.attrs["record"])["success"]}
    result = dict(status="passed", episodes=rows, paired_prefix_checks=len(seeds),
                  note="Implementation and scripted expert checks, not learned policy performance")
    (args.directory / "verification.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
