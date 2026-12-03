import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path('/home/eslab/lerobot')
sys.path.insert(0,str(ROOT/'project/scripts/train'))
sys.path.insert(0,str(ROOT/'project/scripts/tools'))
from train_smolvla_pcgrad_pilot import (TASK1_ID,TASK2_ID,TASK1_EPISODE_RANGES,TASK2_EPISODE_RANGES,
    SameColorBalancedSampler,split_sampler,fingerprint_tensors,resolve_local_path)
from analyze_smolvla_transport_direction import table

experiment = ROOT/'outputs/train/smolvla_865base_branch247_split25_fp32_pcgrad_pilot_1000step_seed42_20261016'
out = ROOT/'var/research/pcgrad_pilot_retention_20261017'
split = json.loads((experiment/'episode_split.json').read_text())['validation_episodes']
roots = {task:resolve_local_path(identifier) for task,identifier in [('Task1',TASK1_ID),('Task2',TASK2_ID)]}
sampler = SameColorBalancedSampler(roots['Task1']/'meta/episodes/chunk-000/file-000.parquet',
    roots['Task2']/'meta/episodes/chunk-000/file-000.parquet',TASK1_EPISODE_RANGES,TASK2_EPISODE_RANGES,
    batch_size_per_task=16,seed=42)
split_sampler(sampler,split)
arrays = {}
for task,path in roots.items():
    data = table(path).sort_values('index')
    assert np.array_equal(data['index'].to_numpy(),np.arange(len(data)))
    commands = np.stack(data.action)
    metadata = pd.read_parquet(path/'meta/episodes/chunk-000/file-000.parquet')
    end_by_frame = np.empty(len(data),np.int64)
    for p in metadata.itertuples():
        end_by_frame[p.dataset_from_index:p.dataset_to_index] = p.dataset_to_index
    arrays[task] = (commands, data.episode_index.to_numpy(),end_by_frame)
logs = {arm:pd.read_csv(experiment/arm/'training_metrics.csv') for arm in ['OFF','GLOBAL','MODULE']}
rows = []
for step in range(1,1001):
    color,one,two = sampler.sample_step()
    digest = fingerprint_tensors([np.array(one,np.int64),np.array(two,np.int64)])
    assert all(log.iloc[step-1].batch_fingerprint == digest for log in logs.values())
    for task,indices in [('Task1',one),('Task2',two)]:
        commands,episodes,ends = arrays[task]
        target_count = 0;open_count = 0;chunks_open = 0
        for i in indices:
            assert int(episodes[i]) not in split[task]
            target = commands[i:min(i+50,ends[i])]
            opened = target[:,5] >= 35
            target_count += len(target);open_count += int(opened.sum());chunks_open += int(opened.any())
        rows.append(dict(step=step,color=color,task=task,anchors=16,valid_action_targets=target_count,
                         targets_open35=open_count,chunks_containing_open35=chunks_open))
frame = pd.DataFrame(rows)
frame.to_csv(out/'sampling_coverage_steps.csv',index=False)
summary = frame.groupby(['task','color'],as_index=False)[['anchors','valid_action_targets','targets_open35','chunks_containing_open35']].sum()
summary['open35_target_fraction'] = summary.targets_open35/summary.valid_action_targets
summary['open35_chunk_fraction'] = summary.chunks_containing_open35/summary.anchors
summary.to_csv(out/'sampling_coverage_by_color.csv',index=False)
pooled = frame.groupby('task')[['anchors','valid_action_targets','targets_open35','chunks_containing_open35']].sum()
pooled['open35_target_fraction'] = pooled.targets_open35/pooled.valid_action_targets
pooled['open35_chunk_fraction'] = pooled.chunks_containing_open35/pooled.anchors
report = dict(all_1000_batch_fingerprints_reproduced_for_all_three_arms=True,
              validation_episodes_excluded=True,coverage=pooled.reset_index().to_dict('records'),
              meaning='Opening target commands are present in actual sampled future chunks; unweighted count of native valid target frames, not proof of adequate loss contribution.',
              limitations=['No causal conclusion about opening suppression.',
                  'The >=35 threshold is a command convention, not a measured physical opening.'])
(out/'sampling_audit.json').write_text(json.dumps(report,indent=2)+'\n')
(out/'sampling_audit_source.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(report,indent=2))
