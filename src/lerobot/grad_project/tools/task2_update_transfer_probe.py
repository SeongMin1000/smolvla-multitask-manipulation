"""Reversible one-step T2 interventions on original575; no robot or model export.

Fresh AdamW, full original trainability, deterministic FP32 without augmentation.
Evaluation episodes are excluded from these updates, NOT from original training.
"""

import argparse
import gc
import json
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import pandas as pd

from lerobot.grad_project.paths import lerobot_root


def combine_gradients(arm, gripper, objective):
    if objective == "arm":
        return arm
    if objective == "gripper":
        return gripper
    if objective != "full":
        raise ValueError(objective)
    if arm is None and gripper is None:
        return None
    return (0 if arm is None else arm * (5 / 6)) + (0 if gripper is None else gripper / 6)


def focus_slice(frame, release):
    end = release - frame
    if not 14 <= end < 50:
        raise ValueError("Reference opening must include its preceding14 steps")
    return slice(end - 14, end + 1)


def main():
    import torch
    import pyarrow.dataset as arrow
    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    from analyze_smolvla_descent_slot_direction import URDFFK
    from analyze_smolvla_transport_direction import release_frame, JOINTS
    from analyze_smolvla_gradient_conflict import prepare_torch_batch
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors
    from lerobot.grad_project.tools.instruction_loss_probe import sha, write_json
    from lerobot.grad_project.tools.task1_center_bias_probe import center_metrics

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--eval-episodes", type=int, default=8)
    p.add_argument("--update-batch", type=int, default=8)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--draws", type=int, default=2)
    p.add_argument("--colors", nargs="+", default=["Red", "Yellow", "Wood", "Green", "Blue"])
    p.add_argument("--lrs", nargs="+", type=float, default=[2e-8, 2e-7])
    p.add_argument("--seed", type=int, default=20261120)
    a = p.parse_args()
    out = a.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "source.py").write_bytes(Path(__file__).read_bytes())
    start = time.monotonic()
    ck = root / "outputs/train/smolvla_multitask_5blocks_v3_575ep_fullft_b16_300k/checkpoints/285000/pretrained_model"
    data = root / "eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1"
    geom = json.loads((root / "outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation/validation.json").read_text())
    assert sha(Path(geom["urdf"])) == geom["urdf_sha256"]
    fk = URDFFK(geom["urdf"])
    fk.validate()
    normal = np.array(geom["table_plane_normal"])
    plane = np.eye(3) - np.outer(normal, normal)
    refs = pd.read_csv(root / "var/research/575_task1_center_bias_100ep_20261117/target_references.csv")
    targets = {c: refs.query("offset==0 and task=='Task2' and color==@c")[["x_m", "y_m", "z_m"]].iloc[0].to_numpy() for c in a.colors}
    ann = json.loads((data / "meta/rwfm_learn_segments.json").read_text())["episodes"]
    rt = json.loads(subprocess.check_output(["git", "show", "71c125aa3:project/config/runtime.json"], cwd=root))
    observe = np.array([rt["poses"]["observe"][k] for k in JOINTS])
    raw = arrow.dataset(data / "data", format="parquet").to_table(
        columns=["episode_index", "frame_index", "index", "action", "task_index"],
        filter=arrow.field("episode_index") < 575).to_pandas()
    colors = ["Red", "Yellow", "Wood", "Green", "Blue"]
    contexts, truth = {}, {}
    for ep, part in raw.groupby("episode_index"):
        ep = int(ep)
        part = part.sort_values("frame_index")
        actions = np.stack(part.action)
        assert set(part.task_index) == {0 if ep < 353 else 1}
        for cyc in ann[str(ep)]["cycles"]:
            color = colors[cyc["cycle_index"] - 1]
            if color not in a.colors:
                continue
            release = release_frame(actions, cyc["mask_start_frame"], cyc["mask_end_frame"], observe)
            if release is None or release - cyc["mask_start_frame"] < 14:
                continue
            frame = max(cyc["mask_start_frame"], release - 47)
            if frame + 50 > len(actions):
                continue
            contexts[ep, color] = dict(episode=ep, color=color, task="Task1" if ep < 353 else "Task2",
                frame=frame, release=release, index=int(part.iloc[frame]["index"]))
            truth[ep, color] = actions[frame:frame + 50]
    del raw, part, actions
    rng = np.random.default_rng(a.seed)
    eval_eps = {}
    for task, pool in [("Task1", range(353)), ("Task2", range(353, 575))]:
        eligible = [ep for ep in pool if all((ep, c) in contexts for c in a.colors)]
        eval_eps[task] = sorted(rng.choice(eligible, a.eval_episodes, replace=False).tolist())
    plans = []
    for color in a.colors:
        pool = [ep for ep in range(353, 575) if (ep, color) in contexts and ep not in eval_eps["Task2"]]
        selected = rng.choice(pool, a.update_batch * a.repeats, replace=False).reshape(a.repeats, a.update_batch)
        for rep, eps in enumerate(selected):
            plans.append(dict(color=color, repeat=rep, updates=[contexts[int(ep), color] for ep in eps]))
    hashes = {f.name: sha(f) for f in ck.iterdir() if f.is_file()}
    manifest = dict(checkpoint=str(ck), checkpoint_hashes=hashes, data_root=str(data), args=vars(a) | {"output": str(out)},
        evaluation_episodes=eval_eps, plans=plans, geometry=geom,
        evaluation_contexts=[contexts[ep, c] for task in eval_eps for ep in eval_eps[task] for c in a.colors],
        limitations=["Single fresh AdamW step; historical optimizer moments and original training trajectory are not replayed.",
            "Same-color near-placement50-frame loss, FP32 eval mode, no augmentation; not original uniform training sampler.",
            "Evaluation episodes excluded from these updates but included in original575 training.",
            "Nominal FK commanded gripper positions, no physical feedback, grasp/contact verification, or task success measurement.",
            "Arm and gripper objectives have different Adam preconditioning; their effects are not additive shares of the full effect.",
            "Two update batches and eight evaluation episodes per task are exploratory, not confirmatory statistics."])
    write_json(out / "manifest.json", manifest)
    torch.set_num_threads(6)
    torch.manual_seed(a.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dataset = LeRobotDataset("eslab1234/" + data.name, root=data,
        delta_timestamps={"action": [i / 30 for i in range(50)]}, return_uint8=True)
    policy = load_policy_preserving_checkpoint_dtype(ck, "cuda").float().eval()
    pre, post = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(ck))
    named = [(n, v) for n, v in policy.named_parameters() if v.requires_grad]
    params = [v for _, v in named]
    originals = [v.detach().cpu().clone() for v in params]
    write_json(out / "trainability.json", {"trainable": sum(v.numel() for v in params), "parameters": [n for n, _ in named]})

    def reset(verify=False):
        with torch.no_grad():
            for v, old in zip(params, originals, strict=True):
                v.copy_(old)
                v.grad = None
                if verify:
                    assert torch.equal(v.detach().cpu(), old)
        policy.eval()
        policy.reset()

    def batch(c):
        s = dataset[c["index"]]
        assert int(s["episode_index"]) == c["episode"] and int(s["frame_index"]) == c["frame"]
        assert int(s["task_index"]) == (0 if c["task"] == "Task1" else 1)
        b = prepare_torch_batch([s], pre, torch.device("cuda"))
        assert not b["action_is_pad"].any()
        return b

    def fm_args(c, salt):
        seed = a.seed + c["episode"] * 1000 + colors.index(c["color"]) * 10 + salt
        gen = torch.Generator().manual_seed(seed)
        noise = torch.randn(1, 50, policy.config.max_action_dim, generator=gen).cuda()
        # Inverse CDF of Beta(1.5,1); isolated RNG, unchanged before/after.
        t = (torch.rand(1, generator=gen).pow(1 / 1.5) * .999 + .001).cuda()
        return noise, t

    def values(b, noise, t):
        return policy.model(*policy.prepare_images(b), b["observation.language.tokens"],
            b["observation.language.attention_mask"], policy.prepare_state(b), policy.prepare_action(b),
            noise=noise, time=t)[:, :, :6]

    def evaluate(color):
        rows = []
        for task in ["Task1", "Task2"]:
            for ep in eval_eps[task]:
                c = contexts[ep, color]
                b = batch(c)
                noise, t = fm_args(c, 700000)
                with torch.inference_mode():
                    loss = values(b, noise, t)
                row = dict(task=task, episode=ep, color=color, fm_full=loss.mean().item(),
                    fm_arm=loss[:, :, :5].mean().item(), fm_gripper=loss[:, :, 5].mean().item())
                if task == "Task1":
                    metrics = []
                    b.pop("action", None)
                    window = focus_slice(c["frame"], c["release"])
                    ref_xyz = fk.points(truth[ep, color])[window]
                    for draw in range(a.draws):
                        gn, _ = fm_args(c, 900000 + draw)
                        policy.reset()
                        with torch.inference_mode():
                            pred = post(policy.predict_action_chunk(b, noise=gn)).cpu().numpy()[0]
                        assert np.isfinite(pred).all()
                        metrics.append(center_metrics(fk.points(pred)[window], ref_xyz, targets[color], plane))
                    row.update({k: float(np.mean([m[k] for m in metrics])) for k in metrics[0]})
                rows.append(row)
        return pd.DataFrame(rows)

    base = {}
    for color in a.colors:
        base[color] = evaluate(color)
        print("BASELINE", color, round(time.monotonic() - start, 1), flush=True)
    pd.concat(base.values()).to_csv(out / "baseline.csv", index=False)
    repeat_check = evaluate(a.colors[0])
    numeric = repeat_check.select_dtypes("number").columns
    assert np.allclose(repeat_check[numeric], base[a.colors[0]][numeric], atol=1e-7, rtol=0, equal_nan=True)
    rows, updates = [], []
    for plan in plans:
        color = plan["color"]
        reset(verify=True)
        ga, gg = [None] * len(params), [None] * len(params)
        train_before = []
        for c in plan["updates"]:
            b = batch(c)
            noise, t = fm_args(c, 100000)
            losses = values(b, noise, t)
            la, lg = losses[:, :, :5].mean(), losses[:, :, 5].mean()
            train_before.append([la.item(), lg.item()])
            for acc, loss, retain in [(ga, la, True), (gg, lg, False)]:
                grads = torch.autograd.grad(loss, params, allow_unused=True, retain_graph=retain)
                for i, g in enumerate(grads):
                    if g is not None:
                        assert torch.isfinite(g).all()
                        cpu = g.detach().cpu() / len(plan["updates"])
                        if acc[i] is None:
                            acc[i] = cpu
                        else:
                            acc[i].add_(cpu)
                del grads
            del b, losses, la, lg
        for objective in ["full", "arm", "gripper"]:
            for lr in a.lrs:
                reset()
                opt = torch.optim.AdamW(params, lr=lr, betas=(.9, .95), eps=1e-8, weight_decay=1e-10, foreach=False)
                for v, arm, grip in zip(params, ga, gg, strict=True):
                    g = combine_gradients(arm, grip, objective)
                    v.grad = None if g is None else g.to(v.device)
                norm = torch.nn.utils.clip_grad_norm_(params, 10.).item()
                assert np.isfinite(norm)
                opt.step()
                opt.zero_grad(set_to_none=True)
                del opt, g
                delta_sq = sum(float((v.detach().cpu() - old).double().square().sum()) for v, old in zip(params, originals, strict=True))
                identity = dict(color=color, repeat=plan["repeat"], objective=objective, lr=lr)
                result = evaluate(color)
                before = base[color].set_index("episode")
                for r in result.to_dict("records"):
                    original = before.loc[r["episode"]]
                    row = identity | r
                    for k in result.select_dtypes("number").columns:
                        if k != "episode":
                            row["before_" + k] = float(original[k])
                            row["delta_" + k] = float(r[k] - original[k])
                    rows.append(row)
                train_after = []
                for c in plan["updates"]:
                    b = batch(c)
                    noise, t = fm_args(c, 100000)
                    with torch.inference_mode():
                        loss = values(b, noise, t)
                    train_after.append([loss[:, :, :5].mean().item(), loss[:, :, 5].mean().item()])
                updates.append(identity | dict(gradient_norm=norm, update_norm=delta_sq**.5,
                    train_arm_before=float(np.mean(train_before, axis=0)[0]), train_grip_before=float(np.mean(train_before, axis=0)[1]),
                    train_arm_after=float(np.mean(train_after, axis=0)[0]), train_grip_after=float(np.mean(train_after, axis=0)[1])))
                pd.DataFrame(rows).to_csv(out / "evaluation.csv", index=False)
                pd.DataFrame(updates).to_csv(out / "updates.csv", index=False)
                write_json(out / "status.json", dict(complete=False, conditions=len(updates), elapsed_seconds=time.monotonic()-start))
                print("DONE", identity, round(time.monotonic()-start, 1), flush=True)
        del ga, gg
        gc.collect()
    reset(verify=True)
    assert all(sha(ck / name) == digest for name, digest in hashes.items())
    df = pd.DataFrame(rows)
    metrics = [k for k in df if k.startswith("delta_")]
    df.groupby(["color", "repeat", "objective", "lr", "task"])[metrics].mean().to_csv(out / "summary.csv")
    write_json(out / "status.json", dict(complete=True, conditions=len(updates), elapsed_seconds=time.monotonic()-start,
        checkpoint_files_unchanged=True, parameters_restored_exactly=True, no_op_repeat_passed=True,
        peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9))


if __name__ == "__main__":
    main()
