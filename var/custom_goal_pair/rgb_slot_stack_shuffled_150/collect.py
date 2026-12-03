"""Collect 75 paired Panda layouts; resume from completed two-episode shards."""
import json
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path("/mnt/sda1/lerobot_experiments/panda_rgb_shuffled_150_slot8_stack4")
SEEDS = range(75)


def collect(seed):
    from lerobot.grad_project.simulation.panda_three_block_pair import record

    dest = ROOT/"parts"/f"{seed:03}"
    if not dest.exists():
        record(dest, [seed], None)
    rows = json.loads((dest/"meta/scenarios.json").read_text())
    assert [row["seed"] for row in rows] == [seed, seed]
    return rows


def verify(root, rows):
    import av
    import numpy as np
    import pyarrow.parquet as pq
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.grad_project.simulation.panda_three_block_pair import COLORS, PROMPTS, TASKS, layout, spawn_order

    ds = LeRobotDataset("local/panda_rgb_shuffled_150", root=root, video_backend="pyav")
    assert ds.num_episodes == len(rows) == 150
    assert len(ds) == sum(row["frames"] for row in rows)
    orders = Counter()
    for seed in SEEDS:
        pair = rows[2*seed:2*seed+2]
        assert [r["task"] for r in pair] == list(TASKS)
        assert pair[0]["spawn"] == pair[1]["spawn"] == layout(seed)[0]["spawn_poses"]
        order = sorted(COLORS, key=lambda c:pair[0]["spawn"][c]["xy"][1])
        assert order == spawn_order(seed)
        orders["-".join(order)]+=1
        for idx, row in enumerate(pair, 2*seed):
            assert row["success"] and row["grasps"] == list(COLORS)
            ep=ds.meta.episodes[idx]
            assert row["prompt"] == PROMPTS[row["task"]] and ep["length"] == row["frames"]
            for frame in (0, row["frames"]-1):
                sample=ds[ep["dataset_from_index"]+frame]
                assert sample["task"] == row["prompt"] and int(sample["episode_index"])==idx
                assert all(tuple(sample[f"observation.images.camera{i}"].shape)==(3,512,512) for i in (1,2))
        # Both prompts share the same physical observations and actions through the first grasp.
        for col in ("action","observation.state"):
            trace=pq.read_table(ROOT/"parts"/f"{seed:03}"/"data",columns=[col]).column(0)
            a=np.asarray(trace.to_pylist(), dtype=np.float32)
            k=pair[0]["placements"][0]["phases"]["place"]
            assert k==pair[1]["placements"][0]["phases"]["place"]
            stop=k+(col=="observation.state")
            np.testing.assert_array_equal(a[:stop], a[pair[0]["frames"]:pair[0]["frames"]+stop])
    assert sorted(orders.values())==[12,12,12,13,13,13]
    for color in COLORS:
        assert [sum(n for pattern,n in orders.items() if pattern.split("-")[i]==color) for i in range(3)]==[25]*3
    for camera in (1,2):
        total=0
        for video in sorted((root/"videos"/f"observation.images.camera{camera}").rglob("*.mp4")):
            with av.open(str(video)) as container:
                stream=container.streams.video[0]
                assert (stream.width,stream.height,float(stream.average_rate))==(512,512,20)
                total+=stream.frames
        assert total==len(ds)
    landings = {}
    for task in TASKS:
        trials = [r for r in rows if r["task"] == task]
        errs = np.array([r["landing"]["xy_errors_mm"] for r in trials])
        radial = np.linalg.norm(errs, axis=2)
        assert np.all(errs.std(axis=0) > .05)
        assert radial.max() <= (8 if task == "slot" else 4)
        summary = dict(mean_mm=float(radial.mean()), max_mm=float(radial.max()),
                       xy_std_mm_by_color=errs.std(axis=0).tolist(),
                       shrunk_offset_layouts=sum(r["placement_scale"] < 1 for r in trials))
        if task == "slot":
            summary["minimum_edge_gap_along_y_mm"] = min(min(r["landing"]["adjacent_y_clearance_mm"]) for r in trials)
        else:
            summary["supported_three_layer_stacks"] = sum(all(r["landing"]["layer_contacts"]) for r in trials)
        landings[task] = summary
    return dict(layouts=len(SEEDS),episodes=len(rows),frames=len(ds),slot=75,stack=75,landings=landings,
                first_try_lifts=sum(len(r["grasps"]) for r in rows),initial_orders=dict(sorted(orders.items())),
                per_color_left_center_right=[25,25,25],fps=20)


def main():
    from lerobot.datasets.aggregate import aggregate_datasets
    (ROOT/"parts").mkdir(parents=True,exist_ok=True)
    with ProcessPoolExecutor(max_workers=4,mp_context=get_context("spawn")) as pool:
        groups=list(pool.map(collect,SEEDS))
    rows=[r for group in groups for r in group]
    dest=ROOT/"lerobot"
    if not dest.exists():
        with TemporaryDirectory(dir=ROOT) as tmp:
            stage=Path(tmp)/"dataset"
            aggregate_datasets(["local/panda_rgb_slot_stack"]*len(SEEDS),"local/panda_rgb_shuffled_150",
                               roots=[ROOT/"parts"/f"{i:03}" for i in SEEDS],aggr_root=stage,
                               concatenate_data=False,concatenate_videos=False)
            (stage/"meta/scenarios.json").write_text(json.dumps(rows,indent=2))
            stage.rename(dest)
    report=verify(dest,rows)
    (ROOT/"verification.json").write_text(json.dumps(report,indent=2))
    print(json.dumps(report),flush=True)


if __name__=="__main__":
    main()
