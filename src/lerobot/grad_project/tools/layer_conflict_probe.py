"""Frozen 575 checkpoint: full-FT layer gradient geometry with within-task controls.

No optimizer, parameter updates, hardware, or uploads. Stage labels are inherited
command-based heuristics, not manually verified contact or branch annotations.
"""

from __future__ import annotations

import argparse
import collections
import gc
import json
import math
from pathlib import Path
import sys
import time

from lerobot.grad_project.paths import lerobot_root


def module_key(name):
    for marker, family in [("lm_expert.layers.", "expert"),
                           ("text_model.model.layers.", "vlm"),
                           ("text_model.layers.", "vlm"),
                           ("vision_model.encoder.layers.", "vision")]:
        if marker in name:
            layer, rest = name.split(marker)[1].split(".", 1)
            kind = "attention" if "attn" in rest else "mlp" if "mlp" in rest else "norm"
            return f"{family}.{int(layer):02d}.{kind}"
    return name.rsplit(".", 1)[0]


def write(path, obj):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + "\n")
    tmp.replace(path)


def write_csv(path, frame):
    tmp = path.with_suffix(".tmp")
    frame.to_csv(tmp, index=False)
    tmp.replace(path)


def main():
    import numpy as np
    import pandas as pd
    import torch

    root = lerobot_root()
    sys.path.insert(0, str(root / "project/scripts/tools"))
    from analyze_smolvla_gradient_conflict import prepare_torch_batch
    from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
    from lerobot.grad_project.tools.instruction_loss_probe import sha
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.factory import make_pre_post_processors

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--repeats", type=int, default=2)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--max-conditions", type=int)
    p.add_argument("--seed", type=int, default=20261117)
    p.add_argument("--windows", type=int, nargs="+", default=[15, 50])
    args = p.parse_args()
    assert args.batch_size * 2 <= 16 and set(args.windows) <= {15, 50}
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / "source.py").write_bytes(Path(__file__).read_bytes())
    torch.set_num_threads(6)
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    checkpoint = root / "outputs/train/smolvla_multitask_5blocks_v3_575ep_fullft_b16_300k/checkpoints/285000/pretrained_model"
    old_path = root / "var/research/task1_slot_interference_plan_20261017/manifest.json"
    old = json.loads(old_path.read_text())
    data_root = Path(old["data_root"])
    annotations_path = data_root / "meta/rwfm_learn_segments.json"
    annotations = json.loads(annotations_path.read_text())["episodes"]
    colors = ["Red", "Yellow", "Wood", "Green", "Blue"]
    # Reuse data-only eligible episodes, not model-selected difficult examples.
    pools = collections.defaultdict(dict)
    for condition in old["plan"]:
        for task in ["Task1", "Task2"]:
            for c in condition[task]:
                pools[task, condition["color"]][c["episode"]] = c
    plans = []
    for color in colors:
        for repeat in range(args.repeats):
            rng = np.random.default_rng(args.seed + 100 * colors.index(color) + repeat)
            selected = {}
            for task in ["Task1", "Task2"]:
                pool = list(pools[task, color].values())
                selected[task] = [pool[i] for i in rng.choice(len(pool), 2 * args.batch_size, replace=False)]
            for stage in ["approach", "post_grasp_transport", "pre_release"]:
                item = dict(condition=len(plans), color=color, repeat=repeat, stage=stage)
                for task in selected:
                    contexts = []
                    for c in selected[task]:
                        cycle = annotations[str(c["episode"])]["cycles"][colors.index(color)]
                        if stage == "approach":
                            frame = cycle["close_frame"] - 30
                            assert frame >= cycle["observe_start_frame"]
                        elif stage == "post_grasp_transport":
                            frame = cycle["mask_start_frame"]
                            assert frame + 14 < c["release_frame"]
                        else:
                            frame = c["release_frame"] - 14
                        contexts.append(dict(episode=c["episode"], frame=frame,
                            index=c["index"] - c["frame"] + frame,
                            close_frame=cycle["close_frame"], release_frame=c["release_frame"]))
                    item[task + "A"] = contexts[:args.batch_size]
                    item[task + "B"] = contexts[args.batch_size:]
                plans.append(item)
    if args.max_conditions:
        plans = plans[:args.max_conditions]
    manifest = dict(checkpoint=str(checkpoint), weight_sha256=sha(checkpoint / "model.safetensors"),
        checkpoint_files={f.name: sha(f) for f in checkpoint.iterdir() if f.suffix == ".json" or "processor.safetensors" in f.name},
        source_plan_sha256=sha(old_path), annotation_sha256=sha(annotations_path),
        data_root=str(data_root), config=vars(args) | {"output": str(out)}, plan=plans,
        arithmetic="FP32, TF32 disabled, eval mode, no augmentation; original trainability retained; no optimizer",
        loss="Mean FM velocity MSE over six real joints and first N episode-valid actions. N=15 local diagnostic; N=50 full real-action chunk. RWFM learn masks NOT applied.",
        randomness="Same Gaussian noise and Beta(1.5,1)*.999+.001 time per sample position across four batches; new paired draw each condition",
        stage_definitions=dict(approach="30 commands before heuristic gripper close", post_grasp_transport="20 commands after heuristic close", pre_release="14 commands before heuristic opening"),
        limitations=["Original 575 data, likely training-exposed; not held-out performance.",
            "Command heuristics are not confirmed grasp/contact or actual branch boundaries.",
            "Same color and stage do not mean identical observation/state.",
            "50-action horizon can cross stage boundaries; 15-action loss isolates local command window.",
            "Repeated colors/stages/conditions can reuse episodes; no independent-rollout significance claims.",
            "Current local gradient geometry cannot reconstruct historical training cause or establish physical harm."])
    write(out / "manifest.json", manifest)
    print("Loading data and checkpoint", flush=True)
    dataset = LeRobotDataset("eslab1234/" + data_root.name, root=data_root,
        delta_timestamps={"action": [i / 30 for i in range(50)]}, return_uint8=True)
    policy = load_policy_preserving_checkpoint_dtype(checkpoint, "cuda").float().eval()
    pre, _ = make_pre_post_processors(policy_cfg=policy.config, pretrained_path=str(checkpoint))
    named = [(n, v) for n, v in policy.named_parameters() if v.requires_grad]
    write(out / "parameters.json", [dict(name=n, group=module_key(n), shape=list(v.shape), count=v.numel(), trainable=v.requires_grad) for n, v in policy.named_parameters()])
    params = [v for _, v in named]
    rows, losses, connectivity = [], [], []
    started = time.monotonic()

    def gradients(contexts, noise, times, window, label, item):
        accumulated = [None] * len(params)
        loss_sum = 0.
        for position, c in enumerate(contexts):
            raw = dataset[c["index"]]
            assert int(raw["episode_index"]) == c["episode"] and int(raw["frame_index"]) == c["frame"]
            assert int(raw["task_index"]) == (0 if label.startswith("Task1") else 1)
            batch = prepare_torch_batch([raw], pre, torch.device("cuda"))
            values = policy.model(*policy.prepare_images(batch), batch["observation.language.tokens"],
                batch["observation.language.attention_mask"], policy.prepare_state(batch), policy.prepare_action(batch),
                noise=noise[position:position+1], time=times[position:position+1])[:, :window, :6]
            valid = ~batch["action_is_pad"][:, :window]
            assert valid.all(), "Selected diagnostic windows must be episode-valid"
            loss = values.mean()
            assert torch.isfinite(loss)
            grads = torch.autograd.grad(loss, params, allow_unused=True)
            loss_sum += loss.item() / len(contexts)
            for i, g in enumerate(grads):
                if g is not None:
                    assert torch.isfinite(g).all(), named[i][0]
                    value = g.detach().cpu() / len(contexts)
                    if accumulated[i] is None:
                        accumulated[i] = value
                    else:
                        accumulated[i].add_(value)
            del grads, loss, values, batch
        losses.append(dict(condition=item["condition"], batch=label, window=window, loss=loss_sum))
        if item["condition"] == 0:
            connectivity.extend(dict(batch=label, window=window, name=n, has_gradient=g is not None)
                for (n, _), g in zip(named, accumulated, strict=True))
        return accumulated

    for item in plans:
        torch.manual_seed(args.seed + item["condition"])
        noise = torch.randn(args.batch_size, 50, policy.config.max_action_dim, device="cuda")
        times = (torch.distributions.Beta(1.5, 1.).sample((args.batch_size,)) * .999 + .001).cuda()
        for window in args.windows:
            gs = {label: gradients(item[label], noise, times, window, label, item)
                  for label in ["Task1A", "Task1B", "Task2A", "Task2B"]}
            for label, a, b in [("cross_A", "Task1A", "Task2A"), ("cross_B", "Task1B", "Task2B"),
                                 ("within_T1", "Task1A", "Task1B"), ("within_T2", "Task2A", "Task2B")]:
                sums = collections.defaultdict(lambda: np.zeros(3, dtype=np.float64))
                for (name, _), x, y in zip(named, gs[a], gs[b], strict=True):
                    if x is None and y is None:
                        continue
                    # Float64 accumulation avoids large-tensor FP32 cancellation.
                    xx = x.double().square().sum().item() if x is not None else 0.
                    yy = y.double().square().sum().item() if y is not None else 0.
                    xy = (x.double() * y.double()).sum().item() if x is not None and y is not None else 0.
                    v = np.array([xx, yy, xy])
                    sums[module_key(name)] += v
                    sums["ALL"] += v
                for group, (xx, yy, xy) in sums.items():
                    norm = math.sqrt(xx * yy)
                    rows.append(dict(condition=item["condition"], color=item["color"], repeat=item["repeat"],
                        stage=item["stage"], window=window, comparison=label, group=group,
                        norm_a=math.sqrt(xx), norm_b=math.sqrt(yy), dot=xy,
                        cosine=xy / norm if norm > 1e-20 else float("nan"), conflict=xy < 0))
            del gs
            gc.collect()
            write_csv(out / "raw_geometry.csv", pd.DataFrame(rows))
            write_csv(out / "losses.csv", pd.DataFrame(losses))
            write_csv(out / "connectivity.csv", pd.DataFrame(connectivity))
            write(out / "status.json", dict(condition=item["condition"], total=len(plans), window=window,
                elapsed_seconds=time.monotonic()-started, peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9))
            print(f"{item['condition']+1}/{len(plans)} {item['color']} {item['stage']} window={window} elapsed={time.monotonic()-started:.1f}s", flush=True)
    df = pd.DataFrame(rows)
    df["comparison_type"] = df.comparison.map(lambda s: "cross" if s.startswith("cross") else s)
    summary = df.groupby(["window", "stage", "group", "comparison_type"]).agg(
        mean_cosine=("cosine", "mean"), min_cosine=("cosine", "min"),
        conflict_rate=("conflict", "mean"), mean_dot=("dot", "mean"), n=("cosine", "count")).reset_index()
    summary.to_csv(out / "summary.csv", index=False)
    assert sha(checkpoint / "model.safetensors") == manifest["weight_sha256"]
    write(out / "status.json", dict(complete=True, conditions=len(plans), unchanged_checkpoint=True,
        elapsed_seconds=time.monotonic()-started, peak_gpu_gb=torch.cuda.max_memory_allocated()/1e9))
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
