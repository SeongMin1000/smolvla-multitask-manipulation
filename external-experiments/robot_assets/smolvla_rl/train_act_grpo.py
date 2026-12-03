"""Online GRPO (Group Relative Policy Optimization) Training for ACT Policy on SO-101.

This script fine-tunes the ACT policy (eslab1234/task1_hybrid_5blocks_v3_223ep_merged_act_b16_v1)
using group relative policy optimization with critic-free advantage estimation.
"""

import os
import sys
import json
import time
import math
import argparse
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from huggingface_hub import hf_hub_download

# Headless rendering setup
os.environ["MUJOCO_GL"] = "egl"

from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy, OBS_IMAGES
from lerobot.policies.factory import make_pre_post_processors
from so101_env import SO101FiveBlocksEnv

DEFAULT_MODEL_ID = "eslab1234/task1_hybrid_5blocks_v3_223ep_merged_act_b16_v1"


def create_act_policy_and_ref(model_id: str, device: str):
    """Load ACT policy, freeze backbone, and create frozen reference policy for KL regularization."""
    config_path = hf_hub_download(model_id, "config.json")
    with open(config_path) as f:
        cfg_dict = json.load(f)
    cfg_dict.pop("type", None)
    policy_cfg = ACTConfig(**cfg_dict)

    print(f"[*] Loading ACT Policy from: {model_id}")
    policy = ACTPolicy.from_pretrained(model_id)
    policy.to(device)
    policy.eval()  # Keep eval mode to disable dropout/VAE-encoder assert, gradients work via autograd

    # Freeze Vision Backbone (ResNet) to stabilize representations & save memory
    trainable_params = []
    frozen_params = 0
    for name, param in policy.model.named_parameters():
        if "backbone" in name or "vae_encoder" in name:
            param.requires_grad = False
            frozen_params += param.numel()
        else:
            param.requires_grad = True
            trainable_params.append(param)

    total_params = sum(p.numel() for p in policy.parameters())
    trainable_num = sum(p.numel() for p in trainable_params)
    print(f"[*] Trainable parameters: {trainable_num:,} / {total_params:,} ({trainable_num/total_params*100:.1f}%)")

    # Frozen Reference Policy for KL calculation
    print(f"[*] Creating Frozen Reference Policy for KL regularization")
    ref_policy = ACTPolicy.from_pretrained(model_id)
    ref_policy.to(device)
    ref_policy.eval()
    for p in ref_policy.parameters():
        p.requires_grad = False

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=model_id
    )

    return policy, ref_policy, policy_cfg, preprocessor, postprocessor


def forward_act_policy(policy: ACTPolicy, batch: dict[str, torch.Tensor]) -> torch.Tensor:
    """Forward pass through ACT Transformer decoder with z=0 to get action chunk prediction."""
    if policy.config.image_features:
        batch = dict(batch)
        batch[OBS_IMAGES] = [batch[key] for key in policy.config.image_features]
    
    # policy.model(batch)[0] returns (B, chunk_size, action_dim)
    return policy.model(batch)[0]


def compute_gaussian_log_prob(action_sampled: torch.Tensor, action_mean: torch.Tensor, std: float) -> torch.Tensor:
    """Compute Gaussian log probability for action chunks.
    
    Args:
        action_sampled: (B, H, D) sampled actions
        action_mean: (B, H, D) predicted mean actions
        std: noise standard deviation
    Returns:
        log_prob: (B,) scalar log prob per chunk
    """
    var = std ** 2
    log_std = math.log(std)
    log_probs = -0.5 * (((action_sampled - action_mean) ** 2) / var + 2 * log_std + math.log(2 * math.pi))
    return log_probs.sum(dim=(-1, -2))


def collect_group_rollouts(
    env: SO101FiveBlocksEnv,
    policy: ACTPolicy,
    preprocessor,
    postprocessor,
    group_size: int = 4,
    group_seed: int = 42,
    action_std: float = 0.08,
    execute_chunk_steps: int = 50,
    device: str = "cuda"
):
    """Collect `group_size` trajectories from the exact same initial scene setup."""
    group_data = []

    for member_idx in range(group_size):
        obs, info = env.reset(seed=group_seed)
        policy.reset()

        ep_reward = 0.0
        step_count = 0
        traj_chunks = []
        is_success = False
        is_lifted = False

        while step_count < env.max_steps:
            # Format observation batch
            raw_batch = {
                "observation.images.top": torch.from_numpy(obs["observation.images.top"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                "observation.images.wrist": torch.from_numpy(obs["observation.images.wrist"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                "observation.state": torch.from_numpy(obs["observation.state"]).unsqueeze(0).float(),
            }
            batch = preprocessor(raw_batch)
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)

            with torch.no_grad():
                mean_chunk = forward_act_policy(policy, batch)  # (1, 100, 6)
                noise = torch.randn_like(mean_chunk) * action_std
                sampled_chunk = mean_chunk + noise
                old_log_prob = compute_gaussian_log_prob(sampled_chunk, mean_chunk, std=action_std).item()

            # Convert to unnormalized degrees
            actions_deg = postprocessor(sampled_chunk.cpu()).squeeze(0).numpy()

            # Execute actions in simulation for execute_chunk_steps
            steps_to_run = min(execute_chunk_steps, env.max_steps - step_count)
            chunk_reward = 0.0

            for i in range(steps_to_run):
                obs, r, term, trunc, info = env.step(actions_deg[i])
                chunk_reward += r
                step_count += 1
                if info.get("is_lifted", False):
                    is_lifted = True
                if info.get("is_success", False):
                    is_success = True
                    break
                if term or trunc:
                    break

            ep_reward += chunk_reward

            traj_chunks.append({
                "batch": {k: v.detach().cpu() for k, v in batch.items() if isinstance(v, torch.Tensor)},
                "sampled_chunk": sampled_chunk.detach().cpu(),
                "old_log_prob": old_log_prob,
            })

            if is_success or term or trunc:
                break

        group_data.append({
            "chunks": traj_chunks,
            "reward": ep_reward,
            "is_success": is_success,
            "is_lifted": is_lifted,
            "steps": step_count
        })

    return group_data


def evaluate_policy(env: SO101FiveBlocksEnv, policy: ACTPolicy, preprocessor, postprocessor, num_episodes: int = 10, execute_chunk_steps: int = 50, device: str = "cuda"):
    """Evaluate policy deterministically (without exploration noise)."""
    successes = 0
    lifteds = 0
    total_rewards = []

    for ep in range(num_episodes):
        obs, info = env.reset(seed=1000 + ep)
        policy.reset()

        ep_reward = 0.0
        step_count = 0
        ep_success = False
        ep_lifted = False

        while step_count < env.max_steps:
            raw_batch = {
                "observation.images.top": torch.from_numpy(obs["observation.images.top"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                "observation.images.wrist": torch.from_numpy(obs["observation.images.wrist"]).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                "observation.state": torch.from_numpy(obs["observation.state"]).unsqueeze(0).float(),
            }
            batch = preprocessor(raw_batch)
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)

            with torch.no_grad():
                mean_chunk = forward_act_policy(policy, batch)

            actions_deg = postprocessor(mean_chunk.cpu()).squeeze(0).numpy()
            steps_to_run = min(execute_chunk_steps, env.max_steps - step_count)

            for i in range(steps_to_run):
                obs, r, term, trunc, info = env.step(actions_deg[i])
                ep_reward += r
                step_count += 1
                if info.get("is_lifted", False):
                    ep_lifted = True
                if info.get("is_success", False):
                    ep_success = True
                    break
                if term or trunc:
                    break

            if ep_success or term or trunc:
                break

        if ep_success:
            successes += 1
        if ep_lifted:
            lifteds += 1
        total_rewards.append(ep_reward)

    success_rate = (successes / num_episodes) * 100.0
    lift_rate = (lifteds / num_episodes) * 100.0
    mean_reward = float(np.mean(total_rewards))
    return success_rate, lift_rate, mean_reward


def main():
    parser = argparse.ArgumentParser(description="ACT Online GRPO Training")
    parser.add_argument("--model_id", type=str, default=DEFAULT_MODEL_ID)
    parser.add_argument("--num_updates", type=int, default=300)
    parser.add_argument("--group_size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--action_std", type=float, default=0.08)
    parser.add_argument("--clip_eps", type=float, default=0.2)
    parser.add_argument("--kl_coeff", type=float, default=0.05)
    parser.add_argument("--execute_chunk_steps", type=int, default=50)
    parser.add_argument("--max_env_steps", type=int, default=300)
    parser.add_argument("--eval_interval", type=int, default=20)
    parser.add_argument("--eval_episodes", type=int, default=10)
    parser.add_argument("--save_dir", type=str, default="/mnt/sda1/smolvla_rl/act_grpo_checkpoints")
    args = parser.parse_args()

    os.makedirs(args.save_dir, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"[*] Training on device: {device} ({torch.cuda.get_device_name(0) if device == 'cuda' else 'CPU'})")

    env = SO101FiveBlocksEnv(max_steps=args.max_env_steps)
    policy, ref_policy, policy_cfg, preprocessor, postprocessor = create_act_policy_and_ref(args.model_id, device)

    trainable_params = [p for p in policy.parameters() if p.requires_grad]
    optimizer = AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)

    # Initial Baseline Eval
    print("\n" + "=" * 60)
    print("[*] Running Baseline Zero-Shot Evaluation (Deterministic)...")
    base_sr, base_lr, base_mr = evaluate_policy(
        env, policy, preprocessor, postprocessor,
        num_episodes=args.eval_episodes,
        execute_chunk_steps=args.execute_chunk_steps,
        device=device
    )
    print(f"[+] Baseline Eval -> Success Rate: {base_sr:.1f}% | Lift Rate: {base_lr:.1f}% | Mean Reward: {base_mr:.2f}")
    print("=" * 60 + "\n")

    history = {
        "updates": [],
        "loss": [],
        "mean_reward": [],
        "group_success_count": [],
        "eval_updates": [0],
        "eval_success_rate": [base_sr],
        "eval_lift_rate": [base_lr],
        "eval_mean_reward": [base_mr]
    }

    start_time = time.time()
    best_eval_sr = base_sr

    print(f"[*] Starting GRPO Training Loop ({args.num_updates} updates, group_size={args.group_size})...\n")

    for update_idx in range(1, args.num_updates + 1):
        update_start = time.time()
        group_seed = int(np.random.randint(0, 1000000))

        # 1. Group Rollout Collection
        group_data = collect_group_rollouts(
            env=env,
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            group_size=args.group_size,
            group_seed=group_seed,
            action_std=args.action_std,
            execute_chunk_steps=args.execute_chunk_steps,
            device=device
        )

        rewards = np.array([g["reward"] for g in group_data], dtype=np.float32)
        successes = [g["is_success"] for g in group_data]
        lifteds = [g["is_lifted"] for g in group_data]

        mean_r = float(rewards.mean())
        std_r = float(rewards.std()) + 1e-6
        advantages = (rewards - mean_r) / std_r

        # 2. GRPO Loss & Policy Gradient
        optimizer.zero_grad()
        total_loss = 0.0
        total_chunks = sum(len(g["chunks"]) for g in group_data)

        if total_chunks > 0:
            for member_idx, g in enumerate(group_data):
                adv = advantages[member_idx]
                if abs(adv) < 1e-7:
                    continue  # Skip if advantage is zero

                for item in g["chunks"]:
                    batch = {k: v.to(device) for k, v in item["batch"].items()}
                    sampled_chunk = item["sampled_chunk"].to(device)
                    old_log_prob = item["old_log_prob"]

                    # Forward current policy
                    curr_mean_chunk = forward_act_policy(policy, batch)
                    curr_log_prob = compute_gaussian_log_prob(sampled_chunk, curr_mean_chunk, std=args.action_std)

                    # Forward frozen reference policy for KL penalty
                    with torch.no_grad():
                        ref_mean_chunk = forward_act_policy(ref_policy, batch)

                    # PPO-Clipped Policy Loss
                    ratio = torch.exp(curr_log_prob - old_log_prob)
                    surr1 = ratio * adv
                    surr2 = torch.clamp(ratio, 1.0 - args.clip_eps, 1.0 + args.clip_eps) * adv
                    policy_loss = -torch.min(surr1, surr2).mean()

                    # KL Penalty (MSE distance in normalized action space)
                    kl_penalty = F.mse_loss(curr_mean_chunk, ref_mean_chunk)

                    chunk_loss = (policy_loss + args.kl_coeff * kl_penalty) / total_chunks
                    chunk_loss.backward()
                    total_loss += chunk_loss.item()

            torch.nn.utils.clip_grad_norm_(trainable_params, max_norm=1.0)
            optimizer.step()

        update_time = time.time() - update_start
        history["updates"].append(update_idx)
        history["loss"].append(total_loss)
        history["mean_reward"].append(mean_r)
        history["group_success_count"].append(sum(successes))

        # Logging
        success_str = f"{sum(successes)}/{args.group_size}"
        lift_str = f"{sum(lifteds)}/{args.group_size}"
        print(f"[{update_idx:03d}/{args.num_updates:03d}] "
              f"Time: {update_time:.1f}s | "
              f"Loss: {total_loss:.4f} | "
              f"Mean Rew: {mean_r:6.2f} (std {std_r-1e-6:.2f}) | "
              f"Group Success: {success_str} (Lift: {lift_str}) | "
              f"Rew: {[round(r, 1) for r in rewards]}")

        # 3. Periodic Deterministic Evaluation
        if update_idx % args.eval_interval == 0:
            print("\n" + "-" * 50)
            print(f"[*] Running Evaluation @ Update {update_idx}...")
            eval_sr, eval_lr, eval_mr = evaluate_policy(
                env, policy, preprocessor, postprocessor,
                num_episodes=args.eval_episodes,
                execute_chunk_steps=args.execute_chunk_steps,
                device=device
            )
            print(f"[+] Eval @ {update_idx:03d} -> Success: {eval_sr:.1f}% | Lift: {eval_lr:.1f}% | Mean Rew: {eval_mr:.2f}")
            print("-" * 50 + "\n")

            history["eval_updates"].append(update_idx)
            history["eval_success_rate"].append(eval_sr)
            history["eval_lift_rate"].append(eval_lr)
            history["eval_mean_reward"].append(eval_mr)

            # Save checkpoint
            ckpt_path = os.path.join(args.save_dir, f"act_grpo_update_{update_idx:03d}")
            policy.save_pretrained(ckpt_path)
            if eval_sr >= best_eval_sr:
                best_eval_sr = eval_sr
                best_path = os.path.join(args.save_dir, "act_grpo_best")
                policy.save_pretrained(best_path)
                print(f"[★] New Best Checkpoint Saved to: {best_path}")

    # Final Save
    final_path = os.path.join(args.save_dir, "act_grpo_final")
    policy.save_pretrained(final_path)
    
    with open(os.path.join(args.save_dir, "training_history.json"), "w") as f:
        json.dump(history, f, indent=2)

    total_time = time.time() - start_time
    print("\n" + "=" * 60)
    print(f"[✔] Training Finished in {total_time/60:.1f} minutes!")
    print(f"[*] Final Model Saved to: {final_path}")
    print(f"[*] Best Eval Success Rate: {best_eval_sr:.1f}%")
    print("=" * 60)


if __name__ == "__main__":
    main()
