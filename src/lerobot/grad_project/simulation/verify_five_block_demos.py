"""Audit collected five-block episodes and replay saved actions without state forcing."""

import argparse
import json
from pathlib import Path

import h5py
import imageio.v2 as imageio
import numpy as np

from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector
from lerobot.grad_project.simulation.five_block_goal_pair import make_env


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--skip-replay", action="store_true")
    args = parser.parse_args()
    records = json.loads((args.directory / "summary.json").read_text())
    protocol = json.loads((args.directory / "protocol.json").read_text())
    config = json.loads((args.directory / "scene_config.json").read_text())
    accepted = json.loads((args.directory / "accepted.json").read_text())
    assert accepted == [r["file"] for r in records if r["success"] and not protocol["physics_only"]]
    results = []
    for record in records:
        order = record.get('order', config['order'])
        if protocol.get('scenario_mode'):
            from lerobot.grad_project.simulation.generate_grid_scenarios import read_csv
            plan = record['episode_plan']
            task_index = 1 if record['task'] == 'slot' else 2
            rows = read_csv(args.directory / f'Task{task_index}_138ep_Scenario.csv')
            expected = rows[(plan['episode'] - 1) * 5:plan['episode'] * 5]
            assert plan['rows'] == expected
            assert order == [row[3].lower() for row in expected] == plan['order']
            assert plan['prompt'] == record['prompt']
            assert plan['layout'] == record['spawn_layout']
            for row in expected:
                placement = plan['layout'][row[3].lower()]
                assert placement['zone_id'] == row[4] and placement['micro_position'] == row[5]
        with h5py.File(args.directory / record["file"]) as f:
            assert json.loads(f.attrs['record']) == record
            actions, states, physics = f["action"][:], f["state"][:], f["physics"][:]
            n = record["frames"]
            assert actions.shape == (n, 7) and states.shape == (n, 8) and len(physics) == n
            for values in (actions, states, physics):
                assert np.isfinite(values).all()
            assert np.max(np.abs(actions)) <= 1
            phases = f["phase"][:].astype(str)
            colors = f["color"][:].astype(str)
            geometry = json.loads(f["geometry_json"][()])
            assert len(phases) == len(colors) == len(geometry) == n
            if record["success"]:
                end = record["train_end_exclusive"]
                assert n - end == 100 and np.all(phases[end:] == "stability_check")
                placed = [e for e in record["events"] if e["event"] == "placed"]
                lifted = [e for e in record["events"] if e["event"] == "lift"]
                assert [e["color"] for e in placed] == [e["color"] for e in lifted] == order
                last = 0
                for lift, place in zip(lifted, placed, strict=True):
                    assert last < lift["frame"] < place["frame"] <= end
                    last = place["frame"]
                assert all(g[record["task"]] for g in geometry[end:])
                xyz = np.array([[g["positions"][c] for c in order] for g in geometry[end:]])
                assert np.max(np.linalg.norm(xyz - xyz[0], axis=2)) <= .002
                assert min(np.linalg.norm(np.array(geometry[-1]["eef_xyz"]) - p) for p in xyz[-1]) >= .10
            if record["video"]:
                for cam in protocol["cameras"]:
                    assert f[f"obs/{cam}_image"].shape == (n, protocol["image_size"], protocol["image_size"], 3)
                with imageio.get_reader(args.directory / record["video"]) as reader:
                    assert sum(1 for _ in reader) == n
            max_phys, max_state, max_goal = 0., 0., 0.
            if not args.skip_replay:
                env = make_env(record["task"], record["seed"], render=False,
                               config_path=args.directory / "scene_config.json",
                               cameras=tuple(protocol['cameras']),
                               start_zone=record.get('start_zone'), target_block=record.get('target_block'))
                try:
                    if record.get('episode_plan') is not None:
                        from lerobot.grad_project.simulation.scenario_layout import resolve_plan
                        generated = resolve_plan(env, record['episode_plan']['rows'], record['seed'], protocol['micro_mm'])
                        assert generated == record['episode_plan']
                        env.set_episode_plan(record['episode_plan'])
                    obs = env.reset()
                    for t, action in enumerate(actions):
                        max_phys = max(max_phys, float(np.max(np.abs(env.sim.get_state().flatten() - physics[t]))))
                        max_state = max(max_state, float(np.max(np.abs(state_vector(obs) - states[t]))))
                        obs, _, _, _ = env.step(action)
                        geo = env.geometry()
                        for task in ("slot", "stack"):
                            assert geo[task] == geometry[t][task]
                        for c in config["order"]:
                            max_goal = max(max_goal, float(np.max(np.abs(np.array(geo["positions"][c]) - geometry[t]["positions"][c]))))
                    np.testing.assert_allclose(env.sim.get_state().flatten(), f["final_physics"][:], atol=1e-8, rtol=0)
                    assert max_phys < 1e-8 and max_state < 1e-6 and max_goal < 1e-8
                finally:
                    env.close()
            results.append(dict(name=record["name"], frames=n, success=record["success"],
                                replayed=not args.skip_replay, max_physics_error=max_phys,
                                max_state_error=max_state, max_object_error=max_goal))
            print(json.dumps(results[-1]), flush=True)
    pairs = []
    # CSV Task1/2 deliberately use DISJOINT source zones. Equal initial states or
    # common action prefixes are only contracts of the legacy paired-layout run.
    for seed in ([] if protocol.get('scenario_mode') else sorted({r["seed"] for r in records})):
        pair = {r["task"]: r for r in records if r["seed"] == seed}
        if set(pair) != {"slot", "stack"}:
            continue
        a, b = pair["slot"], pair["stack"]
        assert a["initial_state_hash"] == b["initial_state_hash"]
        assert a["initial_image_hash"] == b["initial_image_hash"]
        prefix = a["prefix_end"]
        assert prefix == b["prefix_end"]
        if prefix is not None:
            with h5py.File(args.directory / a["file"]) as fa, h5py.File(args.directory / b["file"]) as fb:
                for key in ("action", "state", "physics"):
                    np.testing.assert_array_equal(fa[key][:prefix], fb[key][:prefix])
                if a["video"]:
                    for cam in protocol["cameras"]:
                        np.testing.assert_array_equal(fa[f"obs/{cam}_image"][:prefix], fb[f"obs/{cam}_image"][:prefix])
        pairs.append(dict(seed=seed, common_prefix_frames=prefix))
    (args.directory / "verification.json").write_text(json.dumps(
        dict(status="passed", episodes=results, pairs=pairs, accepted_count=len(accepted)), indent=2))


if __name__ == "__main__":
    main()
