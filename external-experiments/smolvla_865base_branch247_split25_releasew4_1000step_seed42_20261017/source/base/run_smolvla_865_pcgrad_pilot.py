#!/usr/bin/env python3
"""Durable smoke/train/evaluate queue for the matched865 three-arm pilot."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from safetensors import safe_open

ROOT=Path('/home/eslab/lerobot')
NAME='smolvla_865base_branch247_split25_fp32_pcgrad_pilot_1000step_seed42_20261016'
DEFAULT=Path('/mnt/sda1/lerobot_experiments')/NAME
BASE=Path('/home/eslab/.cache/huggingface/hub/models--eslab1234--smolvla_multitask_5blocks_v3_865ep_trimmed_from575_285k_fullft_lr1e5_150k/snapshots/eb236b515e2cc0e1e8d479d455aa733ec9eaaca9')
REFERENCE=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1'
ARMS=['OFF','GLOBAL','MODULE']


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def write(path,obj):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(obj,indent=2));tmp.replace(path)


def controls(root,phase,steps):
    logs={a:pd.read_csv(root/(f'smoke_{a}' if phase=='smoke' else a)/'training_metrics.csv') for a in ARMS}
    reference=logs['OFF']
    for arm,log in logs.items():
        assert len(log)==steps and log.step.tolist()==list(range(1,steps+1))
        for column in ['color','lr_used','batch_fingerprint','input_probe_fingerprint','fm_fingerprint']:
            assert np.array_equal(log[column],reference[column]),(arm,column)
        assert log.loss_t1.iloc[0]==reference.loss_t1.iloc[0] and log.loss_t2.iloc[0]==reference.loss_t2.iloc[0]
        run=root/(f'smoke_{arm}' if phase=='smoke' else arm)
        contract=json.loads((run/'precision_contract.json').read_text())
        assert contract['trainable_parameter_elements_by_dtype']=={'torch.float32':99849312}
        assert contract['optimizer_moment_dtypes']==['torch.float32'] and contract['all_frozen_parameters_unchanged']
        assert (run/'COMPLETE').exists()
        checkpoint=run/'checkpoints'/f'{steps:06d}'/'pretrained_model'
        config=json.loads((checkpoint/'config.json').read_text())
        assert config['train_expert_only'] and config['freeze_vision_encoder'] and not config['train_state_proj']
        with safe_open(checkpoint/'model.safetensors',framework='pt',device='cpu') as saved:
            probe=saved.get_tensor('model.vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.weight')
            assert str(probe.dtype)=='torch.float32'
    assert logs['OFF'].projection_applied.sum()==0
    assert logs['GLOBAL'].projection_applied.sum()>0 and logs['MODULE'].projection_applied.sum()>0
    result=dict(steps=steps,all_three_same_batches_augmented_input_probes_FM_randomness_LR=True,
        initial_losses_identical=True,all_frozen_weights_unchanged=True,FP32_weights_and_moments=True,
        validation_episodes_excluded_from_additional_training=True,
        projection_counts={a:int(d.projection_applied.sum()) for a,d in logs.items()})
    write(root/f'{phase}_controls.json',result);return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['smoke','main'],required=True)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT)
    args=parser.parse_args();out=args.output_dir.resolve();os.chdir(ROOT)
    if args.phase=='smoke':
        out.mkdir(parents=True,exist_ok=False)
        if shutil.disk_usage(out).free<50_000_000_000:raise RuntimeError('Require50GB free for retained pilot checkpoints')
        source=out/'source';source.mkdir()
        paths=[ROOT/'project/scripts/train'/n for n in ['train_smolvla_pcgrad_pilot.py','smolvla_module_pcgrad.py','train_smolvla_same_color_pcgrad.py']]
        paths += [ROOT/'project/scripts/tools'/n for n in ['evaluate_smolvla_pcgrad_pilot.py',
            'evaluate_smolvla_pcgrad_learning_curve.py','evaluate_smolvla_task1_retention.py',
            'evaluate_smolvla_descent.py','analyze_smolvla_gradient_conflict.py',
            'analyze_smolvla_transport_direction.py','analyze_smolvla_descent_slot_direction.py',
            'run_smolvla_865_pcgrad_pilot.py']]
        for path in paths:shutil.copy2(path,source/path.name)
        rng=np.random.default_rng(42)
        ranges={'Task1':{'Red':(0,39),'Yellow':(40,59),'Wood':(60,79),'Green':(80,99),'Blue':(100,119)},
                'Task2':{'Yellow':(0,19),'Blue':(20,39),'Red':(40,79),'Green':(80,101),'Wood':(102,126)}}
        split={};counts={}
        for task,colors in ranges.items():
            split[task]=[];counts[task]={}
            for color,(lo,hi) in colors.items():
                n=max(1,int(math.floor((hi-lo+1)*.1+.5)))
                selected=sorted(rng.choice(np.arange(lo,hi+1),n,replace=False).tolist())
                split[task]+=selected;counts[task][color]=dict(total=hi-lo+1,validation=n,train=hi-lo+1-n)
            split[task].sort()
        assert len(split['Task1'])==12 and len(split['Task2'])==13
        write(out/'episode_split.json',dict(seed=42,validation_episodes=split,counts=counts,
            note='Excluded from this pilot only; parent-model training overlap is not ruled out.'))
        write(out/'experiment_manifest.json',dict(base=str(BASE),base_weight_sha256=sha(BASE/'model.safetensors'),
            arms=ARMS,steps=1000,save_steps=[250,500,1000],schedule_steps=15000,
            batch_per_task=16,microbatch=8,lr=2e-6,final_lr=1e-6,warmup=300,
            source_sha256={p.name:sha(source/p.name) for p in paths},
            evaluation_reference=str(REFERENCE),
            interpretation='Truncated1000-step pilot with the original15k LR schedule. Only gradient projection grouping changes between arms.',
            decision='Inspect all saved steps, Task2 total/directional errors, Task1 and Clean retention; no cherry-picking, physical-success or fully-unseen claim.'))
        link=ROOT/'outputs/train'/NAME
        if link.exists() or link.is_symlink():raise RuntimeError(f'Output link already exists:{link}')
        link.symlink_to(out,target_is_directory=True)
    source=out/'source'
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',
        HF_DATASETS_CACHE=str(out/'cache/datasets'),MPLCONFIGDIR=str(out/'cache/matplotlib'),
        WANDB_MODE='disabled',PYTHONUNBUFFERED='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    manifest=json.loads((out/'experiment_manifest.json').read_text())
    state=dict(pid=os.getpid(),phase=args.phase,output=str(out))
    def stage(name,**extra):
        state.update(state=name,updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**extra)
        write(out/'pipeline_status.json',state);print(name,flush=True)
    def check_sources():
        for name,value in manifest['source_sha256'].items():assert sha(source/name)==value,name
    def train(arm,smoke=False):
        run=out/(f'smoke_{arm}' if smoke else arm)
        check_sources();stage('smoke_'+arm if smoke else 'training_'+arm,current_arm=arm)
        command=[sys.executable,str(source/'train_smolvla_pcgrad_pilot.py'),
            '--mode',arm,'--policy-path',str(BASE),'--output-dir',str(run),
            '--split',str(out/'episode_split.json')]
        if smoke:command+=['--stop-after','15']
        write(out/((f'smoke_{arm}' if smoke else arm)+'_command.json'),dict(argv=command))
        with (out/((f'smoke_{arm}' if smoke else arm)+'_console.log')).open('w') as stream:
            subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    def evaluate(phase):
        check_sources();stage('evaluation_'+phase)
        with (out/f'evaluation_{phase}.log').open('w') as stream:
            subprocess.run([sys.executable,str(source/'evaluate_smolvla_pcgrad_pilot.py'),
                '--experiment',str(out),'--reference-root',str(REFERENCE),'--phase',phase],
                env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        if args.phase=='smoke':
            for arm in ARMS:train(arm,True)
            controls(out,'smoke',15)
            evaluate('baseline');stage('smoke_and_baseline_complete')
        else:
            assert (out/'smoke_controls.json').exists() and (out/'evaluation/BASELINE_COMPLETE').exists()
            assert sha(BASE/'model.safetensors')==manifest['base_weight_sha256']
            for arm in ARMS:train(arm)
            controls(out,'main',1000)
            evaluate('complete')
            assert sha(BASE/'model.safetensors')==manifest['base_weight_sha256']
            (out/'COMPLETE').write_text('Three-arm1000-step cumulative pilot and fixed-cohort evaluation complete.\n')
            stage('complete')
    except BaseException as error:
        state['error']=repr(error);stage('failed');raise


if __name__=='__main__':main()
