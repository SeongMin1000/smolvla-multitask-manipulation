#!/usr/bin/env python3
"""Prepare, verify and run a single4x release-window loss candidate."""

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
import torch
from safetensors import safe_open

ROOT=Path('/home/eslab/lerobot')
CONTROL=ROOT/'outputs/train/smolvla_865base_branch247_split25_fp32_pcgrad_pilot_1000step_seed42_20261016'
REFERENCE=ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1'
REFRESHED=ROOT/'var/research/pcgrad_pilot_retention_20261017/release_refresh'
NAME='smolvla_865base_branch247_split25_releasew4_1000step_seed42_20261017'


def sha(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def write(path,obj):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(obj,indent=2)+'\n');temp.replace(path)


def prepare(out):
    assert (CONTROL/'COMPLETE').exists() and (REFRESHED/'COMPLETE').exists()
    assert shutil.disk_usage(out.parent).free>25_000_000_000
    out.mkdir(exist_ok=False);source=out/'source';source.mkdir()
    old=json.loads((CONTROL/'experiment_manifest.json').read_text())
    for name,digest in old['source_sha256'].items():assert sha(CONTROL/'source'/name)==digest
    shutil.copytree(CONTROL/'source',source/'base')
    paths=[ROOT/'project/scripts/train/train_smolvla_release_weighted_pilot.py',
        ROOT/'project/scripts/tools/run_smolvla_release_weighted_pilot.py',
        ROOT/'project/scripts/tools/evaluate_smolvla_release_weighted_pilot.py',
        ROOT/'project/scripts/tools/analyze_smolvla_pcgrad_pilot_retention.py',
        ROOT/'tests/test_smolvla_release_weighting.py']
    for path in paths:shutil.copy2(path,source/path.name)
    shutil.copy2(CONTROL/'episode_split.json',out/'episode_split.json')
    sys.path.insert(0,str(source/'base'))
    from train_smolvla_pcgrad_pilot import TASK1_ID,TASK2_ID,resolve_local_path
    from analyze_smolvla_transport_direction import table,release_frame,JOINTS
    runtime=json.loads(subprocess.check_output(['git','show','71c125aa3:project/config/runtime.json']))
    observe=np.array([runtime['poses']['observe'][k] for k in JOINTS])
    split=json.loads((out/'episode_split.json').read_text())['validation_episodes']
    annotation=dict(episodes={},rule='First>=35 for3 frames away from historical observe pose; Task1 search after last near-minimum grip;Task2 search after frame5.',
                    excluded_episode_ids=split,before=14,after=2,missing_landmark='Keep all samples and use neutral weight1.')
    coverage={};datasets={}
    for task,identifier,count in [('Task1',TASK1_ID,120),('Task2',TASK2_ID,127)]:
        path=resolve_local_path(identifier)
        info=json.loads((path/'meta/info.json').read_text())
        assert info['fps']==30 and info['total_episodes']==count
        assert info['features']['action']['shape']==[6]
        assert all(key in info['features'] for key in ['observation.images.top','observation.images.wrist'])
        raw=table(path);assert raw.episode_index.nunique()==count
        annotation['episodes'][task]={};missing=[]
        for ep,part in raw.groupby('episode_index'):
            ep=int(ep)
            if ep in split[task]:continue
            action=np.stack(part.sort_values('frame_index').action)
            start=int(np.flatnonzero(action[:,5]<=action[:,5].min()+1.)[-1])+1 if task=='Task1' else 5
            release=release_frame(action,start,len(action),observe)
            if release is None:missing.append(ep)
            annotation['episodes'][task][str(ep)]=dict(release_frame=release,frames=len(action))
        coverage[task]=dict(train_episodes=len(annotation['episodes'][task]),missing_landmark_episodes=missing,
                            validation_episodes=len(split[task]))
        datasets[task]=dict(identifier=identifier,path=str(path),fps=30,episodes=count,
                            parquet_sha256={str(p.relative_to(path)):sha(p) for p in sorted((path/'data').rglob('*.parquet'))})
    write(out/'release_annotations.json',annotation)
    assert sha(Path(old['base'])/'model.safetensors')==old['base_weight_sha256']
    manifest=dict(base=old['base'],base_weight_sha256=old['base_weight_sha256'],control_experiment=str(CONTROL.resolve()),
        evaluation_reference=str(REFERENCE.resolve()),refreshed_control_evaluation=str(REFRESHED.resolve()),
        change_only='Temporal FM loss weight4 inside each training demonstration release[-14,+2] frames; normalized per-task weighted valid-frame mean over all6 action dimensions.',
        release_weight=4,steps=1000,save_steps=[250,500,1000],schedule_steps=15000,seed=42,
        batch_per_task=16,microbatch=8,lr=2e-6,final_lr=1e-6,warmup=300,PCGrad=False,
        episode_split_sha256=sha(out/'episode_split.json'),release_annotations_sha256=sha(out/'release_annotations.json'),
        coverage=coverage,datasets=datasets,
        source_sha256={str(p.relative_to(source)):sha(p) for p in source.rglob('*.py')},
        decision='Inspect every saved checkpoint; primary1000-step refreshed Task2 Clean absolute opening delay and opening3D error; retain Placement and Task1 metrics, full50 opening coverage, and both timing protocols. No selecting favorable endpoint after evaluation.',
        hypothesis='Increasing release-window loss mass may improve release timing; its low frequency is not established as the cause.',
        limitations=['One seed, short training, pilot validation may overlap parent training.',
                     'Recorded-observation FK command predictions; no physical success claims.',
                     'Spatial goals differ between old Clean and corrected Placement; no new replay or goal relabeling in this experiment.'])
    write(out/'experiment_manifest.json',manifest)
    link=ROOT/'outputs/train'/NAME
    if link.exists() or link.is_symlink():raise RuntimeError(f'Output link already exists:{link}')
    link.symlink_to(out,target_is_directory=True)
    print(json.dumps(coverage,indent=2),flush=True)


def compare(run,reference,steps,weights=False):
    candidate=pd.read_csv(run/'training_metrics.csv');control=pd.read_csv(reference/'training_metrics.csv').iloc[:steps]
    assert len(candidate)==len(control)==steps
    for column in ['color','lr_used','batch_fingerprint','input_probe_fingerprint','fm_fingerprint']:
        assert np.array_equal(candidate[column],control[column]),column
    precision=json.loads((run/'precision_contract.json').read_text())
    assert precision['all_frozen_parameters_unchanged'] and precision['optimizer_moment_dtypes']==['torch.float32']
    assert precision['trainable_parameter_elements_by_dtype']=={'torch.float32':99849312}
    assert candidate.projection_applied.sum()==0
    result=dict(steps=steps,same_sampled_batches_augmented_input_probes_FM_noise_time_LR=True,
                frozen_weights_unchanged=True,FP32_weights_and_Adam=True,PCGrad_OFF=True)
    if weights:
        assert np.array_equal(candidate.loss_t1,control.loss_t1) and np.array_equal(candidate.loss_t2,control.loss_t2)
        one=run/'checkpoints'/f'{steps:06d}'/'pretrained_model/model.safetensors'
        two=reference/'checkpoints'/f'{steps:06d}'/'pretrained_model/model.safetensors'
        with safe_open(one,framework='pt',device='cpu') as a,safe_open(two,framework='pt',device='cpu') as b:
            assert a.keys()==b.keys()
            for key in a.keys():assert torch.equal(a.get_tensor(key).view(torch.uint8),b.get_tensor(key).view(torch.uint8)),key
        result['weight1_all_losses_and_checkpoint_tensors_bitwise_equal_retained_OFF']=True
    return result


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--phase',choices=['smoke','main'],required=True)
    parser.add_argument('--output-dir',type=Path,default=Path('/mnt/sda1/lerobot_experiments')/NAME)
    args=parser.parse_args();out=args.output_dir.resolve();os.chdir(ROOT)
    if args.phase=='smoke':prepare(out)
    manifest=json.loads((out/'experiment_manifest.json').read_text());source=out/'source'
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',
        HF_DATASETS_CACHE=str(out/'cache/datasets'),MPLCONFIGDIR=str(out/'cache/matplotlib'),
        PYTHONUNBUFFERED='1',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    state=dict(pid=os.getpid(),phase=args.phase,output=str(out))
    def stage(name,**extra):
        state.update(state=name,updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**extra)
        write(out/'pipeline_status.json',state);print(name,flush=True)
    def check_sources():
        for name,digest in manifest['source_sha256'].items():assert sha(source/name)==digest,name
        assert sha(out/'episode_split.json')==manifest['episode_split_sha256']
        assert sha(out/'release_annotations.json')==manifest['release_annotations_sha256']
    def train(name,factor,smoke=False):
        check_sources();stage('training_'+name)
        command=[sys.executable,str(source/'train_smolvla_release_weighted_pilot.py'),
            '--frozen-source',str(source/'base'),'--release-annotations',str(out/'release_annotations.json'),
            '--release-weight',str(factor),'--mode','OFF','--policy-path',manifest['base'],
            '--output-dir',str(out/name),'--split',str(out/'episode_split.json')]
        if smoke:command+=['--stop-after','15']
        write(out/(name+'_command.json'),dict(argv=command))
        with (out/(name+'_console.log')).open('w') as stream:
            subprocess.run(command,env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
    try:
        if args.phase=='smoke':
            train('smoke_WEIGHT1',1,True)
            neutral=compare(out/'smoke_WEIGHT1',CONTROL/'smoke_OFF',15,True)
            write(out/'neutral_reproduction.json',neutral)
            train('smoke_WEIGHT4',4,True)
            weighted=compare(out/'smoke_WEIGHT4',CONTROL/'OFF',15)
            diagnostic=json.loads((out/'smoke_WEIGHT4/release_weight_diagnostics.json').read_text())
            assert diagnostic['selected_valid_frames']>0 and diagnostic['calls']==30
            assert not np.array_equal(pd.read_csv(out/'smoke_WEIGHT4/training_metrics.csv').loss_t2,
                                      pd.read_csv(CONTROL/'OFF/training_metrics.csv').loss_t2.iloc[:15])
            write(out/'smoke_controls.json',dict(neutral=neutral,weighted=weighted,release_weighting_active=True))
            stage('smoke_complete')
        else:
            assert (out/'smoke_controls.json').exists()
            train('WEIGHTED',4)
            write(out/'main_controls.json',compare(out/'WEIGHTED',CONTROL/'OFF',1000))
            check_sources();stage('evaluating')
            with (out/'evaluation_console.log').open('w') as stream:
                subprocess.run([sys.executable,str(source/'evaluate_smolvla_release_weighted_pilot.py'),
                    '--experiment',str(out)],env=env,stdout=stream,stderr=subprocess.STDOUT,check=True)
            assert sha(Path(manifest['base'])/'model.safetensors')==manifest['base_weight_sha256']
            (out/'COMPLETE').write_text('Single4x release-window candidate and retained controls evaluated.\n')
            stage('complete')
    except BaseException as error:
        stage('failed',error=repr(error));raise


if __name__=='__main__':main()
