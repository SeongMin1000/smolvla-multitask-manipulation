"""Read public demonstrations and check SmolVLA forward/backward, without updates."""

import json
from pathlib import Path


def main():
    import imageio.v2 as imageio
    import numpy as np
    import torch
    from huggingface_hub import snapshot_download
    from torch.utils.data import default_collate

    from lerobot.configs import FeatureType, PolicyFeature, PreTrainedConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors

    root = Path("var/libero")
    out = root / "setup_check"
    manifest = json.loads((root / "pair_manifest.json").read_text())
    episodes = sorted(t["episodes"][0] for t in manifest["tasks"])
    dataset = LeRobotDataset(
        manifest["repo"], root=root / "public_dataset", revision=manifest["revision"],
        episodes=episodes, delta_timestamps={"action": [i / 10 for i in range(50)]},
    )
    index = np.asarray(dataset.hf_dataset.select_columns(["episode_index"])["episode_index"])
    samples = []
    reports = []
    for episode in episodes:
        indices = np.flatnonzero(index == episode)
        sample = dataset[int(indices[0])]
        samples.append(sample)
        assert sample["action"].shape == (50, 7)
        assert sample["observation.state"].shape == (8,)
        frames = []
        for idx in indices:
            row = dataset[int(idx)]
            views = [row[k].permute(1, 2, 0).numpy() for k in
                     ("observation.images.image", "observation.images.image2")]
            frames.append(np.clip(np.concatenate(views, axis=1) * 255, 0, 255).astype(np.uint8))
        video = f"public_demo_ep{episode}.mp4"
        imageio.mimsave(out / video, frames, fps=dataset.fps)
        reports.append({"episode": episode, "task": sample["task"], "frames": len(frames), "video": video})
    print("DATASET_OK", reports, flush=True)

    base = snapshot_download("lerobot/smolvla_base", revision="d9f33c94a60fb382c90dea2164c96845bd955e28",
                             local_files_only=True)
    config = PreTrainedConfig.from_pretrained(base)
    config.input_features = {
        "observation.images.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.images.image2": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 256, 256)),
        "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(8,)),
    }
    config.output_features = {"action": PolicyFeature(type=FeatureType.ACTION, shape=(7,))}
    config.device = "cuda"
    config.freeze_vision_encoder = False
    config.train_expert_only = False
    config.train_state_proj = True
    config.chunk_size = 50
    config.n_action_steps = 10
    torch.manual_seed(20261116)
    policy = SmolVLAPolicy.from_pretrained(base, config=config).to("cuda")
    # Full-dataset stats only for this integration check. Research splits must
    # recompute normalization using training episodes, before fitting any model.
    pre, post = make_smolvla_pre_post_processors(config, dataset_stats=dataset.meta.stats)
    batch = pre(default_collate(samples))
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        predicted = post(policy.predict_action_chunk(dict(batch)))
    assert predicted.shape == (2, 50, 7) and torch.isfinite(predicted).all()
    policy.train()
    policy.zero_grad(set_to_none=True)
    with torch.autocast("cuda", dtype=torch.bfloat16):
        loss, _ = policy(dict(batch))
    assert torch.isfinite(loss)
    loss.backward()
    grads = [p.grad for p in policy.parameters() if p.grad is not None]
    assert grads and all(torch.isfinite(g).all() for g in grads)
    result = {
        "status": "passed", "purpose": "Integration only; no optimizer step or trained checkpoint",
        "base": base, "samples": reports, "predicted_action_shape": list(predicted.shape),
        "state_dimension": 8, "action_dimension": 7, "loss": float(loss.detach()),
        "gradient_tensor_count": len(grads),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "training_scope_for_smoke": "full fine tuning, batch 2, BF16 autocast",
        "normalization": "public full-dataset stats used for smoke only",
    }
    (out / "policy_report.json").write_text(json.dumps(result, indent=2))
    page = (out / "index.html").read_text()
    marker = "<!-- public demonstrations -->"
    page = page.split(marker)[0] + marker + "<h1>공개 시연 예시 — 학습 모델 실행 아님</h1>"
    for item in reports:
        page += f'<h2>{item["task"]} / episode {item["episode"]}</h2>'
        page += f'<video controls width="768" src="{item["video"]}"></video>'
    (out / "index.html").write_text(page)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
