#!/usr/bin/env python3
"""Pilot and matched FP32/valid-frame PCGrad ON/OFF retraining pipeline."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

import numpy as np
import pandas as pd
from safetensors import safe_open
import torch
import yaml

ROOT=Path('/home/eslab/lerobot')
EXPERIMENT='smolvla_822base_branch247_fp32_validmean_pair_v1'
DEFAULT_OUTPUT=Path('/mnt/sda1/lerobot_experiments')/EXPERIMENT
BASE=Path('/home/eslab/.cache/huggingface/hub/models--eslab1234--smolvla_multitask_5blocks_v3_822ep_from865_expertonly_b32_lr5e6_50k/snapshots/e264e0377f624932b8cf43679cc2afd278dfc2bf')
REFERENCE=ROOT/'outputs/train/smolvla_822base_branch247_samecolor_pcgrad_expertonly_lr2e6_15k'
PRIOR=ROOT/'outputs/train/smolvla_822base_branch247_samecolor_pcgrad_OFF_expertonly_lr2e6_15k_seed42/evaluation'
URDF=Path('/mnt/sda1/smolvla_rl/SO-ARM100/Simulation/SO101/so101_new_calib.urdf')


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def write(path,value):
    temporary=path.with_suffix('.tmp');temporary.write_text(json.dumps(value,indent=2));temporary.replace(path)


def control_check(on_path,off_path,steps):
    on=pd.read_csv(on_path/'training_metrics.csv');off=pd.read_csv(off_path/'training_metrics.csv')
    assert len(on)==len(off)==steps
    assert np.array_equal(on.color,off.color) and np.array_equal(on.lr,off.lr)
    assert on.projection_applied.sum()>0 and off.projection_applied.sum()==0
    first=int(on.loc[on.projection_applied==1,'step'].iloc[0])
    assert np.array_equal(on.loc[on.step<=first,['loss_t1','loss_t2']],off.loc[off.step<=first,['loss_t1','loss_t2']])
    contracts=[]
    for run in [on_path,off_path]:
        precision=json.loads((run/'precision_contract.json').read_text())
        assert precision['trainable_parameter_elements_by_dtype']=={'torch.float32':99849312}
        assert precision['optimizer_moment_dtypes']==['torch.float32']
        assert precision['valid_frame_accumulation']
        updates=pd.read_csv(run/'weight_update_diagnostics.csv')
        assert updates.changed_fraction.iloc[-1]>.9
        contracts.append(precision)
    result=dict(steps=steps,identical_color_and_lr_sequences=True,initial_losses_identical=True,
        first_projection_step=first,on_projection_count=int(on.projection_applied.sum()),off_projection_count=0,
        fp32_weights_and_optimizer_moments_verified=True,valid_frame_accumulation=True,
        last_probe_update_fraction_on=float(pd.read_csv(on_path/'weight_update_diagnostics.csv').changed_fraction.iloc[-1]),
        last_probe_update_fraction_off=float(pd.read_csv(off_path/'weight_update_diagnostics.csv').changed_fraction.iloc[-1]))
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['pilot','full'],required=True)
    parser.add_argument('--output-dir',type=Path,default=DEFAULT_OUTPUT)
    args=parser.parse_args();out=args.output_dir.resolve();os.chdir(ROOT)
    torch.set_num_threads(8)
    os.environ.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',PYTHONUNBUFFERED='1',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',MPLCONFIGDIR='/tmp/smolvla-fp32-mpl')
    status=dict(pid=os.getpid(),phase=args.phase,updated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    def stage(name):
        status.update(state=name,updated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        write(out/'status.json',status);print(name,flush=True)
    try:
        if args.phase=='pilot':
            out.mkdir(parents=True,exist_ok=False)
            if shutil.disk_usage(out).free<60_000_000_000:raise RuntimeError('Require at least60GB free for pilot and full pair')
            source=out/'source';source.mkdir()
            files=[ROOT/'project/scripts/train/train_smolvla_same_color_pcgrad.py']
            for name in ['evaluate_smolvla_descent','summarize_smolvla_descent','analyze_smolvla_gradient_conflict',
                'analyze_smolvla_transport_direction','analyze_smolvla_descent_slot_direction',
                'compare_smolvla_single_chunk_direction','analyze_smolvla_chunk_tail_errors','run_smolvla_fp32_pair']:
                files.append(ROOT/f'project/scripts/tools/{name}.py')
            for file in files:shutil.copy2(file,source/file.name)
            config_file=REFERENCE/'wandb/run-20260927_022409-ppymkx6g/files/config.yaml'
            saved=yaml.safe_load(config_file.read_text());config={k:v['value'] for k,v in saved.items() if k!='_wandb'}
            shutil.copy2(config_file,out/'historical_on_config.yaml')
            assert config['steps']==15000 and config['seed']==42
            identity=json.loads((ROOT/'outputs/descent_stages_822_initial_pcgrad_725_v2_20261015/822_base_identity.json').read_text())
            assert sha(BASE/'model.safetensors') in str(identity)
            manifest=dict(base=str(BASE),base_sha256=sha(BASE/'model.safetensors'),historical_config=config,
                source_sha256={p.name:sha(source/p.name) for p in files},
                changes_from_historical=['FP32 trainable weights and AdamW moments','Valid-frame-weighted microbatch accumulation'],
                unchanged=['Base82250k','Task1120+Task2127','Same-color sampling and paired FM','Seed42','LR2e-6to1e-6','Warmup300','15k schedule'],
                note='The corrected ON/OFF pair differs only in projection. Comparisons against historical models change precision and loss accumulation together.')
            write(out/'experiment_manifest.json',manifest)
            link=ROOT/'outputs/train'/EXPERIMENT
            if link.exists() or link.is_symlink():raise RuntimeError(f'Existing path {link}')
            link.symlink_to(out,target_is_directory=True)
        else:
            if not json.loads((out/'pilot_validation.json').read_text())['passed']:
                raise RuntimeError('Pilot did not pass')
            if (out/'ON').exists() or (out/'OFF').exists():raise RuntimeError('Full run already started')
        source=out/'source';manifest=json.loads((out/'experiment_manifest.json').read_text())
        for name,digest in manifest['source_sha256'].items():
            assert sha(source/name)==digest,f'Source snapshot changed: {name}'
        def train(label):
            run=out/(f'pilot_{label}' if args.phase=='pilot' else label)
            config=manifest['historical_config'] | dict(policy_path=str(BASE),output_dir=str(run),
                job_name=f'{EXPERIMENT}_{args.phase}_{label}',use_pcgrad=label=='ON',use_wandb=False,push_to_hub=False,
                trainable_fp32=True,valid_frame_accumulation=True,diagnostic_interval=10 if args.phase=='pilot' else 100)
            if args.phase=='pilot':config.update(stop_after_step=50,save_freq=15000,log_freq=10)
            command=[sys.executable,str(source/'train_smolvla_same_color_pcgrad.py')]
            for key,value in config.items():
                if value is not None:command+=['--'+key.replace('_','-'),str(value).lower() if isinstance(value,bool) else str(value)]
            write(out/f'{args.phase}_{label}_argv.json',dict(argv=command))
            stage(f'{args.phase}_training_{label}')
            with (out/f'{args.phase}_{label}_console.log').open('w') as log:
                subprocess.run(command,check=True,stdout=log,stderr=subprocess.STDOUT)
        train('ON');train('OFF')
        if args.phase=='pilot':
            controls=control_check(out/'pilot_ON',out/'pilot_OFF',50)
            name='model.vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.weight'
            with safe_open(out/'pilot_ON/checkpoints/000050/pretrained_model/model.safetensors',framework='pt',device='cpu') as a,\
                 safe_open(out/'pilot_OFF/checkpoints/000050/pretrained_model/model.safetensors',framework='pt',device='cpu') as b,\
                 safe_open(BASE/'model.safetensors',framework='pt',device='cpu') as base:
                x,y,z=a.get_tensor(name),b.get_tensor(name),base.get_tensor(name).float()
                assert x.dtype==y.dtype==torch.float32 and not torch.equal(x,y)
                controls.update(on_off_probe_different_fraction=float((x!=y).float().mean()),
                    on_probe_changed_from_base_fraction=float((x!=z).float().mean()),
                    off_probe_changed_from_base_fraction=float((y!=z).float().mean()))
                assert controls['on_probe_changed_from_base_fraction']>.9 and controls['off_probe_changed_from_base_fraction']>.9
            write(out/'pilot_validation.json',dict(passed=True,controls=controls,
                decision='Retraining warranted: current FP32 expert updates are represented in weights; previous BF16 rounding limits comparison. Pilot does not establish a performance gain.'))
            stage('pilot_complete');return
        controls=control_check(out/'ON',out/'OFF',15000)
        write(out/'training_control_check.json',controls)
        evaluation=out/'evaluation';stage('evaluating')
        subprocess.run([sys.executable,str(source/'evaluate_smolvla_descent.py'),
            '--model',f'FP32_ON={out}/ON/checkpoints/015000/pretrained_model',
            '--model',f'FP32_OFF={out}/OFF/checkpoints/015000/pretrained_model',
            '--output-dir',str(evaluation),'--plan-from',str(PRIOR/'manifest.json'),
            '--clean-episodes','20','--stride','5','--batch-size','32','--device','cuda'],check=True)
        new=json.loads((evaluation/'manifest.json').read_text());old=json.loads((PRIOR/'manifest.json').read_text())
        assert new['plan']==old['plan']
        old_rows=pd.read_csv(PRIOR/'predictions.csv',dtype={'model':str},low_memory=False)
        new_rows=pd.read_csv(evaluation/'predictions.csv',dtype={'model':str},low_memory=False)
        for spec in old['config']['model']:
            label=spec.split('=',1)[0];shutil.copy2(PRIOR/f'{label}_actions.npy',evaluation/f'{label}_actions.npy')
        (evaluation/'predictions.csv').rename(evaluation/'corrected_pair_predictions.csv')
        pd.concat([old_rows,new_rows],ignore_index=True).to_csv(evaluation/'predictions.csv',index=False)
        new['config']['model']=old['config']['model']+new['config']['model']
        new['fp32_pair_controls']=controls;new['baseline_reuse']=dict(source=str(PRIOR),exact_context_and_noise_reuse=True)
        write(evaluation/'manifest.json',new)
        stage('summarizing')
        subprocess.run([sys.executable,str(source/'summarize_smolvla_descent.py'),str(evaluation)],check=True)
        direction=out/'direction_evaluation'
        subprocess.run([sys.executable,str(source/'analyze_smolvla_descent_slot_direction.py'),
            '--evaluation',str(evaluation),'--urdf',str(URDF),'--output-dir',str(direction)],check=True)
        subprocess.run([sys.executable,str(source/'compare_smolvla_single_chunk_direction.py'),
            '--evaluation',str(evaluation),'--fk-output',str(direction),'--urdf',str(URDF)],check=True)
        stage('complete')
    except BaseException as error:
        if out.exists():status['error']=repr(error);stage('failed')
        raise


if __name__=='__main__':main()
