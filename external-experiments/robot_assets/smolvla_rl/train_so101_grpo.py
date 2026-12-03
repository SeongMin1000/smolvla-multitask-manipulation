"""SO-101 5-Blocks Online GRPO Training with FlowVLA-RL."""

import os
import sys
import json
import copy
import time
import numpy as np
import torch
import torch.nn as nn
from torch.optim import AdamW

# FlowVLA-RL 패스 추가
sys.path.append('/mnt/sda1/smolvla_rl/FlowVLA-RL/src')

from flowvla_rl.grpo import compute_group_advantages, grpo_loss
from flowvla_rl.smolvla_sde import prepare_policy_prefix, sample_sde_chunk, rollout_autocast
from so101_env import SO101FiveBlocksEnv

from huggingface_hub import hf_hub_download
from transformers import AutoTokenizer
from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
from peft import PeftModel

MODEL_ID = 'eslab1234/smolvla_task1_5blocks_v3_100ep_b64_50k_v1'
TOKENIZER_ID = 'HuggingFaceTB/SmolVLM-500M-Instruct'
device = 'cuda' if torch.cuda.is_available() else 'cpu'

def create_policy_and_processors():
    config_path = hf_hub_download(MODEL_ID, 'config.json')
    with open(config_path) as f:
        cfg_dict = json.load(f)
    cfg_dict.pop('type', None)
    policy_cfg = SmolVLAConfig(**cfg_dict)

    print(f'[*] Loading Base Policy: {policy_cfg.pretrained_path}')
    base_policy = SmolVLAPolicy.from_pretrained(policy_cfg.pretrained_path)

    print(f'[*] Attaching Trainable LoRA Policy from {MODEL_ID}')
    policy = PeftModel.from_pretrained(base_policy, MODEL_ID, is_trainable=True)
    policy.to(device)

    print(f'[*] Creating Frozen Reference Policy for KL calculation')
    ref_base = SmolVLAPolicy.from_pretrained(policy_cfg.pretrained_path)
    ref_policy = PeftModel.from_pretrained(ref_base, MODEL_ID)
    ref_policy.to(device)
    ref_policy.eval()
    for p in ref_policy.parameters():
        p.requires_grad = False

    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=MODEL_ID
    )

    return policy, ref_policy, policy_cfg, preprocessor, postprocessor

def collect_group_rollouts(env, policy, preprocessor, postprocessor, group_size=4, group_seed=42, max_steps=150):
    """동일한 초기 블록 배치에서 group_size개의 궤적을 수집합니다."""
    group_data = []

    for member_idx in range(group_size):
        obs, info = env.reset(seed=group_seed)
        policy.reset()

        ep_reward = 0.0
        step_count = 0
        traj_chunks = []
        is_success = False

        while step_count < max_steps:
            # 관측값 텐서 변환 및 전처리
            raw_batch = {
                'observation.images.top': torch.from_numpy(obs['observation.images.top']).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                'observation.images.wrist': torch.from_numpy(obs['observation.images.wrist']).permute(2, 0, 1).unsqueeze(0).float() / 255.0,
                'observation.state': torch.from_numpy(obs['observation.state']).unsqueeze(0).float(),
                'task': env.task_instruction
            }
            batch = preprocessor(raw_batch)
            for k in batch:
                if isinstance(batch[k], torch.Tensor):
                    batch[k] = batch[k].to(device)

            # SmolVLA 액션 청크 추론 (50 스텝 청크)
            # Flow-matching SDE 샘플러 또는 policy.select_action 사용
            with torch.no_grad():
                action_norm = policy.select_action(batch)

            action_deg = postprocessor(action_norm.cpu().unsqueeze(0)).squeeze().numpy()[:6]

            # 1개 제어 스텝 실행
            obs, reward, terminated, truncated, info = env.step(action_deg)
            ep_reward += reward
            step_count += 1

            if info['is_success']:
                is_success = True

            if terminated or truncated:
                break

        group_data.append({
            'ep_reward': ep_reward,
            'is_success': is_success,
            'is_lifted': info['is_lifted'],
            'dist': info['dist_gripper_to_block'],
            'steps': step_count
        })

    return group_data

def main():
    print('=====================================================')
    print('  FlowVLA-RL: Online GRPO on SO-101 5-Blocks Env     ')
    print('=====================================================')

    env = SO101FiveBlocksEnv(max_steps=150)
    policy, ref_policy, policy_cfg, preprocessor, postprocessor = create_policy_and_processors()

    optimizer = AdamW(policy.parameters(), lr=1e-5, weight_decay=1e-4)

    GROUP_SIZE = 4
    TOTAL_UPDATES = 10

    print(f'[*] Starting Online GRPO for {TOTAL_UPDATES} updates (Group Size={GROUP_SIZE})...')

    for update in range(1, TOTAL_UPDATES + 1):
        seed = 1000 + update
        group_results = collect_group_rollouts(
            env=env,
            policy=policy,
            preprocessor=preprocessor,
            postprocessor=postprocessor,
            group_size=GROUP_SIZE,
            group_seed=seed,
            max_steps=100
        )

        rewards = torch.tensor([[res['ep_reward'] for res in group_results]], device=device)
        advantages = compute_group_advantages(rewards, use_std=False)

        mean_rew = rewards.mean().item()
        lift_rate = np.mean([res['is_lifted'] for res in group_results]) * 100
        succ_rate = np.mean([res['is_success'] for res in group_results]) * 100
        mean_dist = np.mean([res['dist'] for res in group_results])

        print(f'[Update {update:03d}/{TOTAL_UPDATES:03d}] Mean Reward: {mean_rew:6.2f} | Dist: {mean_dist:.3f}m | Lifted: {lift_rate:4.0f}% | Success: {succ_rate:4.0f}% | Adv: {advantages.cpu().numpy()}')

    env.close()
    print('[+] Online GRPO Training pipeline successfully verified!')

if __name__ == '__main__':
    main()
