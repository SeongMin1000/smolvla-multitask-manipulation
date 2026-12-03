"""Generate local fixed-board demonstrations with the original Panda expert."""
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

ROOT = Path(__file__).resolve().parent
REPO = "local/panda_three_slots_fixed_board_150ep"
CENTER = (-0.10, 0.0)
PARENT = ROOT.parent / "three_slot_25layouts_75ep_20261123" / "lerobot"


def collect(lid):
    from lerobot.configs import VideoEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.grad_project.simulation.collect_custom_goal_pair import state_vector
    from lerobot.grad_project.simulation.panda_three_slots import HZ, PROMPTS, SLOTS, Layout, RolloutLog, ThreeSlots, expert, layouts

    dest = ROOT / "parts" / f"{lid:03d}"
    if dest.exists():
        return
    _, original = next(layouts("train", 1, lid))
    layout = Layout(CENTER, original.spawn)
    features = json.loads((PARENT / "meta/info.json").read_text())["features"]
    features = {k: {s: v[s] for s in ("dtype", "shape", "names")} for k, v in features.items()
                if k == "action" or k.startswith("observation.")}
    for value in features.values():
        value["shape"] = tuple(value["shape"])
    with TemporaryDirectory(dir=dest.parent) as tmp:
        part = Path(tmp) / "data"
        ds = LeRobotDataset.create(repo_id=REPO, root=part, fps=HZ, features=features, robot_type="panda",
                                   streaming_encoding=True, encoder_threads=2, video_files_size_in_mb=1,
                                   camera_encoder=VideoEncoderConfig(vcodec="h264", pix_fmt="yuv444p",
                                                                    g=24, crf=20, preset="fast"))
        rows = []
        prefix_images = []
        prefix_geometry = []
        for slot in SLOTS:
            env = ThreeSlots(layout, 512)
            try:
                obs = env.start()
                log = RolloutLog(env, slot)
                digest = hashlib.sha256()
                data_hash = hashlib.sha256()
                branch = None
                for phase, action in expert(env, slot):
                    state, pos = state_vector(obs), env.position()
                    # Render the common frames once. Verify all visible geometry
                    # against the physical scene before reusing the camera images.
                    if branch is None:
                        data = env.sim.data
                        geometry = hashlib.sha256()
                        for array in (data.geom_xpos, data.geom_xmat, data.site_xpos, data.site_xmat,
                                      data.cam_xpos, data.cam_xmat):
                            geometry.update(array.tobytes())
                        if slot == SLOTS[0]:
                            images = env.images()
                            prefix_images.append(images)
                            prefix_geometry.append(geometry.digest())
                        else:
                            assert geometry.digest() == prefix_geometry[log.steps], (lid, slot, log.steps)
                            images = prefix_images[log.steps]
                    else:
                        images = env.images()
                    if branch is None:
                        if phase == "branch":
                            branch = log.steps
                            error = float(1000 * np.linalg.norm(pos[:2] - CENTER))
                            fields = (state, *images)
                        else:
                            fields = (state, action, pos, *images)
                        for a in fields:
                            digest.update(a.tobytes())
                    st, act = np.asarray(state, np.float32), np.asarray(action, np.float32)
                    data_hash.update(st.tobytes() + act.tobytes())
                    ds.add_frame({"observation.state": st, "action": act, "task": PROMPTS[slot],
                                  "observation.images.camera1": images[0], "observation.images.camera2": images[1]})
                    obs, *_ = env.step(action)
                    log.update()
                row = dict(log.result(), layout_id=lid, split="train", center=list(CENTER), spawn=list(layout.spawn),
                           branch_frame=branch, branch_xy_error_mm=error, prefix_sha256=digest.hexdigest(),
                           state_action_sha256=data_hash.hexdigest())
                assert row["success"] and row["actual_slot"] == slot and branch == 210 and error < 8, row
                assert row["steps"] == 358
                ds.save_episode()
                rows.append(row)
            finally:
                env.close()
        ds.finalize()
        assert len({r["prefix_sha256"] for r in rows}) == 1
        (part / "records.json").write_text(json.dumps(rows))
        part.rename(dest)
        print(f"collected layout {lid}", flush=True)


def verify(dsroot, rows):
    import av
    import pyarrow.parquet as pq
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.grad_project.simulation.panda_three_slots import PROMPTS, SLOTS

    ds = LeRobotDataset(REPO, root=dsroot, video_backend="pyav")
    assert len(rows) == ds.num_episodes == 150 and len(ds) == 53700
    assert {tuple(r["center"]) for r in rows} == {CENTER}
    assert len({tuple(r["spawn"]) for r in rows}) == 50
    for i in range(50):
        group = rows[3*i:3*i+3]
        assert [r["task"] for r in group] == list(SLOTS) and all(r["layout_id"] == i for r in group)
        assert len({r["prefix_sha256"] for r in group}) == len({tuple(r["spawn"]) for r in group}) == 1
    frames = {k: 0 for k in ("camera1","camera2")}
    for k in frames:
        for path in sorted((dsroot / "videos" / f"observation.images.{k}").glob("*/*.mp4")):
            with av.open(str(path)) as vid:
                stream = vid.streams.video[0]
                assert (stream.width, stream.height, float(stream.average_rate)) == (512,512,20)
                frames[k] += stream.frames
        assert frames[k] == len(ds)
    hashes = [hashlib.sha256() for r in rows]
    counts = [0] * len(rows)
    for path in sorted((dsroot / "data").glob("*/*.parquet")):
        vals = pq.read_table(path, columns=["episode_index","frame_index","observation.state","action"]).to_pandas()
        for idx, frame, st, act in vals.itertuples(index=False, name=None):
            assert frame == counts[idx]
            hashes[idx].update(st.tobytes()+act.tobytes())
            counts[idx] += 1
    assert all(h.hexdigest() == r["state_action_sha256"] and n == 358 for h,r,n in zip(hashes, rows, counts, strict=True))
    for i,r in enumerate(rows):
        for t in (0,210,357):
            sample=ds[i*358+t]
            assert sample["task"] == PROMPTS[r["task"]] and sample["frame_index"].item() == t
            for k in frames:
                assert tuple(sample[f"observation.images.{k}"].shape) == (3,512,512)
    return dict(episodes=150, layouts=50, unique_board_centers=1, board_xy_m=CENTER, unique_spawn_xy=50,
                success=sum(r["success"] for r in rows), per_task={k:50 for k in SLOTS}, frames=len(ds),
                fps=20, resolution=[512,512], frames_per_camera=frames, decoded_camera_samples=900,
                branch_frame=210, shared_prefix_verified_layouts=50,
                max_branch_xy_error_mm=max(r["branch_xy_error_mm"] for r in rows),
                all_state_action_hashes_match=True, encoding="H.264 yuv444p CRF20 GOP24")


def main():
    from lerobot.datasets.aggregate import aggregate_datasets
    from lerobot.grad_project.simulation.three_slot_experiment import report
    (ROOT / "parts").mkdir(exist_ok=True)
    parts = [ROOT / "parts" / f"{i:03d}" for i in range(50)]
    with ProcessPoolExecutor(max_workers=3, mp_context=get_context("spawn")) as pool:
        list(pool.map(collect, range(50)))
    rows = [r for part in parts for r in json.loads((part / "records.json").read_text())]
    (ROOT / "train").mkdir(exist_ok=True)
    report(ROOT / "train", rows)
    root = ROOT / "lerobot"
    if not root.exists():
        with TemporaryDirectory(dir=ROOT) as tmp:
            stage = Path(tmp) / "dataset"
            aggregate_datasets([REPO]*50, REPO, roots=parts, aggr_root=stage,
                               concatenate_videos=False, concatenate_data=False)
            index = [dict(episode_index=i, layout_id=r["layout_id"], task=r["task"],
                          branch_frame=r["branch_frame"], center=r["center"], spawn=r["spawn"]) for i,r in enumerate(rows)]
            (stage/"meta/three_slot_layouts.json").write_text(json.dumps(index,indent=2))
            stage.rename(root)
    prefix_report = root / "meta/prefix_verification.json"
    if not prefix_report.exists():
        from finalize_videos import run
        run()
    summary=verify(root, rows)
    summary["decoded_prefix"] = json.loads(prefix_report.read_text())
    (ROOT/"verification.json").write_text(json.dumps(summary, indent=2))
    print(summary,flush=True)


if __name__ == "__main__":
    main()
