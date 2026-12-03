"""Matched Task2-loss ablation from the real SO-101 Task1 checkpoint."""
import argparse
import csv
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "project/scripts/tools"))

RESEARCH = ROOT / "var/research"
LOG = RESEARCH / "so101_330_task2_loss_ablation_20261127"
STORE = Path("/mnt/sda1/lerobot_experiments") / LOG.name
BASE = (Path.home() / ".cache/huggingface/hub/models--eslab1234--smolvla_task1_5blocks_v3_330ep_fullft_b16_150k_v1"
        / "snapshots/9c559649187e668e0039c8a1bf84ca4434ad300a")
DATA = ROOT / "eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1"
LATER = Path.home() / ".cache/huggingface/lerobot/eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged"
SEED, TOTAL = 1000, 60000
TASK1_END, TASK2_END = 496633, 932830


def write(path, value):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(value, indent=2) + "\n")
    temp.replace(path)


def dataset(path, chunks=True):
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    return LeRobotDataset("eslab1234/" + path.name, root=path, video_backend="pyav", return_uint8=True,
                          delta_timestamps={"action": [k / 30 for k in range(50)]} if chunks else None)


class TaskBatches:
    def __init__(self, start, end):
        self.start, self.end = start, end

    def __len__(self):
        return self.end - self.start

    def __iter__(self):
        import numpy as np

        for step in range(self.start + 1, self.end + 1):
            rng = np.random.default_rng(SEED + step)
            slots = rng.choice(TASK1_END, 8, replace=False)
            stacks = TASK1_END + rng.choice(TASK2_END - TASK1_END, 8, replace=False)
            yield np.concatenate((slots, stacks)).tolist()


def configure():
    import torch

    torch.manual_seed(SEED)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False


def checkpoint(arm, step):
    return STORE / arm / f"{step:06d}"


def check_space(required):
    free = shutil.disk_usage(STORE).free
    if free < required:
        raise RuntimeError(f"{STORE} has {free:,} bytes free; need {required:,}")


def save(arm, step, policy, optimizer, scheduler):
    import torch

    dest = checkpoint(arm, step)
    partial = dest.with_name(dest.name + ".pending")
    partial.mkdir(parents=True, exist_ok=False)
    model = partial / "pretrained_model"
    policy.config.optimizer_lr = 1e-5
    policy.config.scheduler_decay_steps = TOTAL
    policy.config.scheduler_warmup_steps = 1500
    policy.config.scheduler_decay_lr = 1e-6
    policy.config.pretrained_path = str(BASE)
    policy.config.push_to_hub = False
    policy.config.repo_id = None
    policy.save_pretrained(model)
    for src in BASE.glob("policy_*processor*"):
        shutil.copyfile(src, model / src.name)
    torch.save(dict(step=step, arm=arm, optimizer=optimizer.state_dict(), scheduler=scheduler.state_dict()),
               partial / "training_state.pt")
    if (model / "model.safetensors").stat().st_size < 1_000_000_000:
        raise RuntimeError("Incomplete FP32 checkpoint")
    partial.rename(dest)


def train(arm, start, end, *, expert_run=None):
    if checkpoint(arm, end).is_dir():
        return
    import numpy as np
    import pandas as pd
    import torch
    from torch.utils.data import DataLoader
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
    from lerobot.optim.schedulers import CosineDecayWithWarmupSchedulerConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.utils.collate import lerobot_collate_fn
    from train_smolvla_575_fullft_pcgrad_pair import fingerprint, prepare

    configure()
    if expert_run is None:
        check_space(5_250_000_000)
    archive = LOG / arm
    archive.mkdir(exist_ok=True)
    ds = dataset(DATA)
    meta = pd.read_parquet(DATA / "meta/episodes").set_index("episode_index").sort_index()
    orig = meta.loc[:574]
    assert np.array_equal(orig.index, np.arange(575))
    assert (orig.dataset_to_index - orig.dataset_from_index == orig.length).all()
    assert np.array_equal(orig.dataset_from_index.iloc[1:], orig.dataset_to_index.iloc[:-1])
    assert (orig.iloc[0].dataset_from_index, orig.loc[352].dataset_to_index, orig.loc[574].dataset_to_index) == (0, TASK1_END, TASK2_END)
    prompts = pd.read_parquet(DATA / "meta/tasks.parquet").sort_values("task_index").index.tolist()
    assert all(list(v) == [prompts[0]] for v in orig.loc[:352].tasks)
    assert all(list(v) == [prompts[1]] for v in orig.loc[353:].tasks)
    loader = DataLoader(ds, batch_sampler=TaskBatches(start, end), num_workers=6, prefetch_factor=1,
                        collate_fn=lerobot_collate_fn, generator=torch.Generator().manual_seed(SEED))
    batches = iter(loader)
    source = checkpoint(arm, start) / "pretrained_model" if start and expert_run is None else BASE
    policy = load_policy_preserving_checkpoint_dtype(source, "cuda").float().train()
    if expert_run is not None:
        expert_run.configure_policy(policy, arm, start)
    pre, _ = make_pre_post_processors(policy.config, pretrained_path=str(BASE))
    pars = [p for p in policy.parameters() if p.requires_grad]
    assert sum(p.numel() for p in pars) == (402737376 if expert_run is None else expert_run.trainable_count)
    opt = torch.optim.AdamW(pars, lr=1e-5, betas=(.9, .95), eps=1e-8, weight_decay=.01)
    sched = CosineDecayWithWarmupSchedulerConfig(num_warmup_steps=1500, num_decay_steps=TOTAL,
                                                 peak_lr=1e-5, decay_lr=1e-6).build(opt, num_training_steps=TOTAL)
    if start:
        saved = torch.load(checkpoint(arm, start) / "training_state.pt", map_location="cpu", weights_only=True)
        assert (saved["arm"], saved["step"]) == (arm, start)
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        del saved
    weight = float(arm == "ON")
    metrics = archive / f"train_{start:06d}_{end:06d}.csv"
    columns = "step loss_slot loss_stack loss_used preclip_norm clipped lr batch_hash noise_time_hash images_hash seconds".split()
    since = time.monotonic()
    verify = pd.read_csv(LOG / "OFF" / metrics.name).set_index("step") if arm == "ON" else None
    with metrics.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for step, raw in enumerate(batches, start+1):
            assert raw["task"] == [prompts[0]] * 8 + [prompts[1]] * 8
            assert (raw["episode_index"][:8] < 353).all() and raw["episode_index"][8:].min() >= 353 and raw["episode_index"].max() <= 574
            t0 = time.monotonic()
            batch_hash = fingerprint([raw["index"]])
            images_hash = fingerprint([raw["observation.images.top"], raw["observation.images.wrist"]]) if (step == start+1 or step % 1000 == 0) else ""
            batch = prepare(raw, pre)
            torch.manual_seed(2_000_000 + SEED + step)
            noise = policy.model.sample_noise((16,50,32), "cuda")
            phase = policy.model.sample_time(16, "cuda")
            noise_hash = fingerprint([noise, phase])
            if verify is not None:
                baseline = verify.loc[step]
                assert (baseline.batch_hash, baseline.noise_time_hash) == (batch_hash, noise_hash)
                if images_hash:
                    assert baseline.images_hash == images_hash
            opt.zero_grad(set_to_none=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                per_scene, _ = policy(batch, noise=noise, time=phase, reduction="none")
                slot, stack = per_scene[:8].mean(), per_scene[8:].mean()
                loss = slot + weight * stack
            if step == 1 and verify is not None:
                assert abs(float(slot.detach()) - baseline.loss_slot) < 1e-6
                assert abs(float(stack.detach()) - baseline.loss_stack) < 1e-6
            loss.backward()
            norm = float(torch.nn.utils.clip_grad_norm_(pars, 10, error_if_nonfinite=True))
            lr = opt.param_groups[0]["lr"]
            opt.step()
            sched.step()
            writer.writerow(dict(step=step, loss_slot=float(slot.detach()), loss_stack=float(stack.detach()),
                                 loss_used=float(loss.detach()), preclip_norm=norm, clipped=int(norm>10), lr=lr,
                                 batch_hash=batch_hash, noise_time_hash=noise_hash, images_hash=images_hash,
                                 seconds=time.monotonic()-t0))
            if step == start+1 or step % 10 == 0:
                stream.flush()
                elapsed = time.monotonic()-since
                write(archive / "status.json", dict(arm=arm, step=step, target=end, elapsed=elapsed,
                      seconds_per_step=elapsed/(step-start), updated=time.time(), state="training"))
    if expert_run is None:
        save(arm, end, policy, opt, sched)
    else:
        expert_run.save(arm, end, policy, opt, sched)
    write(archive / "status.json", dict(arm=arm, step=end, state="saved", checkpoint=str(checkpoint(arm, end))))


def evaluate(arm, step):
    tag = f"{arm}_{step:06d}"
    dest = LOG / "evaluation"
    dest.mkdir(exist_ok=True)
    if (dest / f"{tag}.json").exists():
        return
    import torch

    with torch.inference_mode():
        _evaluate(arm, step, tag, dest)


def _evaluate(arm, step, tag, dest):
    import numpy as np
    import pandas as pd
    import torch
    from safetensors import safe_open
    from analyze_smolvla_descent_slot_direction import URDFFK
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
    from lerobot.configs.policies import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.utils.collate import lerobot_collate_fn
    from train_smolvla_575_fullft_pcgrad_pair import prepare

    configure()
    if arm == "BASE":
        policy = load_policy_preserving_checkpoint_dtype(BASE, "cuda").float().eval()
    elif (checkpoint(arm, step) / "weights.json").is_file():
        manifest = json.loads((checkpoint(arm, step) / "weights.json").read_text())
        if Path(manifest["base"]) != BASE:
            raise ValueError("Expert checkpoint parent differs from evaluation parent")
        policy = load_policy_preserving_checkpoint_dtype(BASE, "cuda").float().eval()
        params = dict(policy.named_parameters())
        expected = json.loads((LOG / arm / "trainable.json").read_text())["names"]
        with safe_open(manifest["expert"], framework="pt", device="cpu") as saved:
            if set(saved.keys()) != set(expected):
                raise ValueError("Expert checkpoint does not match its trainable parameter list")
            for name in expected:
                value, target = saved.get_tensor(name), params[name]
                if value.dtype != target.dtype or value.shape != target.shape:
                    raise ValueError(f"Expert checkpoint dtype or shape mismatch for {name}")
                target.copy_(value)
    else:
        source = checkpoint(arm, step) / "pretrained_model"
        config = PreTrainedConfig.from_pretrained(source)
        config.device = "cuda"
        policy = SmolVLAPolicy(config).to(device="cuda", dtype=torch.float32).eval()
        state = policy.state_dict()
        with safe_open(source / "model.safetensors", framework="pt", device="cpu") as saved:
            if set(state) != set(saved.keys()):
                raise ValueError("Evaluation checkpoint parameter names differ from policy")
            for name, target in state.items():
                value = saved.get_tensor(name)
                # Frozen expert-only backbone tensors retain their original BF16 weights.
                lossless_upcast = value.dtype == torch.bfloat16 and target.dtype == torch.float32
                if (value.dtype != target.dtype and not lossless_upcast) or value.shape != target.shape:
                    raise ValueError(f"Evaluation checkpoint dtype or shape mismatch for {name}")
                target.copy_(value)
        del state, value
    pre, post = make_pre_post_processors(policy.config, pretrained_path=str(BASE))
    refdir = RESEARCH / "575_task1_center_bias_100ep_20261117"
    geom = json.loads((refdir / "manifest.json").read_text())["geometry"]
    fk = URDFFK(geom["urdf"])
    normal = np.array(geom["table_plane_normal"])
    plane = np.eye(3) - np.outer(normal, normal)
    centers = pd.read_csv(refdir/"target_references.csv").query("offset==0 and task=='Task2'").set_index("color")
    archived = pd.read_csv(RESEARCH/"so101_575_release_motion_20261127/from_observed_start.csv")
    rows = []
    for label, path, table in (("later", LATER, "added_release.csv"), ("original", DATA, "real_release.csv")):
        ds = dataset(path)
        meta = pd.read_parquet(path/"meta/episodes").set_index("episode_index")
        plan = pd.read_csv(RESEARCH/"descent_correction_20261122"/table)
        for first in range(0,len(plan),4):
            group = list(plan.iloc[first:first+4].itertuples())
            examples = [ds[int(meta.at[r.ep,"dataset_from_index"])+r.frame] for r in group]
            for ex,r in zip(examples,group,strict=True):
                assert (int(ex["episode_index"]), int(ex["frame_index"])) == (r.ep, r.frame)
                assert r.frame + 29 == r.release and not ex["action_is_pad"][:30].any()
            raw = lerobot_collate_fn(examples)
            obs = raw["observation.state"].numpy()
            actions = raw["action"].numpy()
            batch = prepare(raw,pre)
            batch.pop("action")
            noise = torch.stack([torch.randn((50,32),generator=torch.Generator().manual_seed(r.seed)) for r in group]).cuda()
            policy.reset()
            pred = post(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
            for i,r in enumerate(group):
                target = centers.loc[r.color,["x_m","y_m","z_m"]].to_numpy(float)
                axis = (target - fk.points(actions[i,29])) @ plane
                axis /= np.linalg.norm(axis)
                startpos = fk.points(obs[i])
                demo = (fk.points(actions[i,25:30]).mean(0)-startpos)@axis*1000
                motion = (fk.points(pred[i,25:30]).mean(0)-startpos)@axis*1000
                rows.append(dict(source=label,ep=r.ep,color=r.color,demo_mm=demo,motion_mm=motion,error_mm=motion-demo))
        del ds
    d = pd.DataFrame(rows).merge(archived[["source","ep","color","demonstration_mm","single330_mm"]],
                                 on=["source","ep","color"],validate="one_to_one")
    assert len(d)==270 and np.allclose(d.demo_mm,d.demonstration_mm,atol=1e-3)
    summary = {}
    for label,g in d.groupby("source"):
        eligible = g.demo_mm < -10
        summary[label] = dict(frames=len(g),eligible_10=int(eligible.sum()),opposite_10=int((eligible & (g.motion_mm>10)).sum()),
                              eligible_5=int((g.demo_mm < -5).sum()),opposite_5=int(((g.demo_mm < -5)&(g.motion_mm>5)).sum()),
                              inward_error_ge20=int((g.error_mm>=20).sum()),
                              equal_color_mean_error_mm=float(g.groupby("color").error_mm.mean().mean()))
    if arm=="BASE":
        summary["max_delta_vs_archived_mm"] = float((d.single330_mm-d.motion_mm).abs().max())
        assert summary["later"]["eligible_10"]==37 and summary["later"]["opposite_10"]==4
    d.to_csv(dest/f"{tag}.csv",index=False)
    # Fixed true-Task2 distribution monitoring; training-domain diagnostic, not a held-out success rate.
    cycles = pd.read_csv(RESEARCH/"575_demo_placement_audit_20261122/all_cycles.csv").query("task==2")
    pool = np.sort(cycles.episode.unique())
    eps = np.random.default_rng(SEED).choice(pool,12,replace=False)
    probes = cycles[cycles.episode.isin(eps)].sort_values(["episode","release"])
    assert len(probes)==60
    ds = dataset(DATA)
    meta = pd.read_parquet(DATA/"meta/episodes").set_index("episode_index")
    errors, fm = [], []
    for first in range(0,len(probes),4):
        group = list(probes.iloc[first:first+4].itertuples())
        ex = [ds[int(meta.at[r.episode,"dataset_from_index"])+int(r.release)-29] for r in group]
        raw = lerobot_collate_fn(ex)
        assert "stack" in raw["task"][0] and (raw["task_index"]==1).all()
        truth = raw["action"].numpy()
        batch = prepare(raw,pre)
        torch.manual_seed(3_000_000+first)
        noise = policy.model.sample_noise((len(ex),50,32),"cuda")
        phase = policy.model.sample_time(len(ex),"cuda")
        values,_=policy(batch,noise=noise,time=phase,reduction="none")
        fm.extend(values.cpu().tolist())
        batch.pop("action")
        policy.reset()
        pred = post(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
        errors.extend(np.linalg.norm((fk.points(pred[:,25:30])-fk.points(truth[:,25:30])).mean(1),axis=1)*1000)
    summary["stack_training_domain"] = dict(frames=len(errors),mean_fk_error_3d_mm=float(np.mean(errors)),mean_fm_loss=float(np.mean(fm)))
    write(dest/f"{tag}.json",summary)
    print(tag,summary,flush=True)


def run(start,end):
    import fcntl
    LOG.mkdir(parents=True,exist_ok=True)
    lock=(LOG / "pipeline.lock").open("a")
    fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    STORE.mkdir(parents=True,exist_ok=True)
    missing = sum(not checkpoint(a,end).is_dir() for a in ("OFF","ON"))
    check_space(5_100_000_000 * missing + (250_000_000 if missing else 0))
    write(LOG/"settings.json",dict(base=str(BASE), storage=str(STORE), seed=SEED, optimizer="FP32 AdamW, lr 1e-5, betas .9/.95, eps 1e-8, wd .01, clip 10", autocast="BF16", learning_rate_schedule="1500 warmup, cosine to 1e-6 at 60000", normalized_with=str(BASE), augmentation=False, task1_episodes=[0,352],task2_episodes=[353,574], directions="positive = Task2 center", task1_frames=TASK1_END, task2_frames=TASK2_END-TASK1_END, batch="shared 8+8 frames, uniform within tasks; separate task means", stages=[["OFF",0],["ON",1]],planned_schedule_steps=TOTAL,requested_milestone=end, video_backend="pyav",checkpoint_bytes_estimate_per_arm=5_100_000_000))
    stages=[("eval","BASE",0)] if start==0 else []
    for arm in ("OFF","ON"):
        stages += [("train",arm,end),("eval",arm,end)]
    try:
        for mode,arm,step in stages:
            write(LOG/"pipeline.json",dict(state="running",phase=mode,arm=arm,step=step,pid=os.getpid(),updated=time.time()))
            cmd=[sys.executable,"-u",__file__,mode,"--arm",arm,"--start",str(start),"--end",str(step)]
            subprocess.run(cmd,check=True)
        reports={a:json.loads((LOG/"evaluation"/f"{a}_{s:06d}.json").read_text()) for a,s in [("BASE",0),("OFF",end),("ON",end)]}
        write(LOG/f"comparison_{end:06d}.json",reports)
        write(LOG/"pipeline.json",dict(state="complete",step=end,updated=time.time()))
    except Exception as err:
        write(LOG/"pipeline.json",dict(state="failed",phase=mode,arm=arm,error=str(err),updated=time.time()))
        raise


if __name__=="__main__":
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument("mode",choices=["run","eval","train"])
    ap.add_argument("--arm",choices=["BASE","OFF","ON"])
    ap.add_argument("--start",type=int,default=0)
    ap.add_argument("--end",type=int,default=10000)
    args=ap.parse_args()
    if args.mode=="run":
        assert 0<=args.start<args.end<=TOTAL
        run(args.start,args.end)
    elif args.mode=="eval":
        evaluate(args.arm,args.end)
    else:
        assert args.arm in ("OFF","ON") and 0<=args.start<args.end<=TOTAL
        train(args.arm,args.start,args.end)
