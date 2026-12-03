#!/usr/bin/env python3
"""Prepare and supervise the authorized575 full-FT OFF/ON10k experiment."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT=Path('/home/eslab/lerobot')
NAME='smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019'
OUT=Path('/mnt/sda1/lerobot_experiments')/NAME
DATA=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
PARENT=ROOT/'outputs/train/smolvla_multitask_5blocks_v3_575ep_fullft_b16_300k/checkpoints/285000/pretrained_model'
PROCESSOR=Path('/home/eslab/.cache/huggingface/hub/models--eslab1234--smolvla_multitask_5blocks_v3_865ep_trimmed_from575_285k_fullft_lr1e5_150k/snapshots/eb236b515e2cc0e1e8d479d455aa733ec9eaaca9')


def write(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,indent=2)+'\n');temp.replace(path)


def digest(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def prepare():
    source=OUT/'source';source.mkdir(exist_ok=False)
    paths=[ROOT/'project/scripts/train/train_smolvla_575_fullft_pcgrad_pair.py',Path(__file__),
        ROOT/'project/scripts/tools/evaluate_smolvla_575_fullft_pair.py',
        ROOT/'project/scripts/tools/evaluate_smolvla_descent.py',
        ROOT/'project/scripts/tools/analyze_smolvla_gradient_conflict.py',
        ROOT/'project/scripts/tools/probe_smolvla_865_component_rollback.py']
    for path in paths:shutil.copy2(path,source/path.name)
    historical=json.loads((ROOT/'var/research/865_history_probe_20261017/manifest.json').read_text())
    t1=sorted({c['episode'] for group in historical['groups'].values() for c in group if c['source']=='Task1_branch'})
    original=json.loads((ROOT/'var/research/865_components_original_task2_20261017/manifest.json').read_text())
    t2=sorted({c['episode'] for c in original['contexts']})
    clean=[48,285,372,448,449,542]
    excluded=sorted(clean+[625+e for e in t1]+t2)
    assert len(excluded)==56 and len(t1)==25 and len(t2)==25
    command=['git','rev-parse','HEAD'];commit=subprocess.check_output(command,cwd=ROOT,text=True).strip()
    manifest=dict(name=NAME,status='candidate',parent=str(PARENT),parent_sha256=digest(PARENT/'model.safetensors'),
        processor=str(PROCESSOR),dataset='eslab1234/multitask_5blocks_v3_865ep_trimmed_merged',
        data_root=str(DATA),data_revision='ad26826a0ccb51531413f684a207a8c8a910b1b1',
        excluded_episodes=excluded,excluded_clean=clean,excluded_Task1_local=t1,excluded_original_Task2=t2,
        training_episodes=809,steps_per_arm=10000,schedule_steps=150000,microbatch=4,workers=4,seed=1000,
        arms=['OFF','GLOBAL'],save_steps=[1000,5000,10000],git_commit=commit,
        source_sha256={p.name:digest(source/p.name) for p in paths},
        comparison='Only PCGrad projection changes; same16 original mixed frames, augmented images, FM noise/time, task contributions and fullFT parameter set.',
        evaluation='Prelocked originalTask2 full descent, CleanTask2, Task1 retention and laterTask2 separately; no closed-loop success claims.',
        precision='All weights FP32, BF16 autocast, FP32 AdamW. Differs from native mixed-weight historical865.',
        limitations=['New controlled recipe, not exact historical865 replay.',
            '56 fixed diagnostic episodes excluded from new training.575 parent may have seen Clean episodes.',
            'Fixed historical865 normalizer includes reserved episodes statistics; not strict unseen validation.',
            'LaterTask2 targets and observation conditions changed together; report separately.',
            'Single training seed and recorded observations/FK commands; no physical rollout.',
            '10k is an initial prefix of the150k schedule; no autonomous extension beyond10k.'])
    write(OUT/'experiment_manifest.json',manifest)
    link=ROOT/'outputs/train'/NAME
    if link.exists() or link.is_symlink():raise RuntimeError('Output already exists')
    link.symlink_to(OUT,target_is_directory=True)
    print('prepared',OUT,flush=True)


def controls(smoke):
    import pandas as pd
    logs={a:pd.read_csv(OUT/(('smoke_' if smoke else '')+a)/'training_metrics.csv') for a in ['OFF','GLOBAL']}
    ref=logs['OFF']
    for arm,log in logs.items():
        assert len(log)==len(ref)
        for key in ['step','n_task1','n_task2','lr','batch_fingerprint','input_fingerprint','fm_fingerprint']:
            assert log[key].equals(ref[key]),(arm,key)
        assert log.loss.iloc[0]==ref.loss.iloc[0],(arm,'initial loss')
        directory=OUT/(('smoke_' if smoke else '')+arm)
        assert (directory/'COMPLETE').exists()
        if smoke:
            assert (directory/'off_equivalence.json').exists()
            assert all(v>0 for v in json.loads((directory/'updated_parameter_probes.json').read_text()).values())
    assert logs['OFF'].projected.sum()==0
    result=dict(same_batches_augmentation_noise_time_lr=True,initial_loss_identical=True,
        steps=len(ref),projection_counts={a:int(d.projected.sum()) for a,d in logs.items()},
        actual_projection_observed=bool(logs['GLOBAL'].projected.sum()))
    if smoke:
        assert json.loads((OUT/'smoke_OFF/initial_probe.json').read_text())==json.loads((OUT/'smoke_GLOBAL/initial_probe.json').read_text())
        result['final_probe_differs']=json.loads((OUT/'smoke_OFF/final_parameter_probe.json').read_text())!=json.loads((OUT/'smoke_GLOBAL/final_parameter_probe.json').read_text())
        if result['actual_projection_observed']:assert result['final_probe_differs']
    write(OUT/('smoke_controls.json' if smoke else 'main_controls.json'),result)
    return result


def pipeline():
    manifest=json.loads((OUT/'experiment_manifest.json').read_text())
    short_tmp=Path('/mnt/sda1/lerobot_experiments/tmp575_1019')
    short_tmp.mkdir(exist_ok=True)
    env=os.environ.copy();env.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',
        HF_DATASETS_CACHE=str(OUT/'cache/datasets'),MPLCONFIGDIR=str(OUT/'cache/matplotlib'),
        TMPDIR=str(short_tmp),PYTHONUNBUFFERED='1',TOKENIZERS_PARALLELISM='false',
        PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    state=dict(pid=os.getpid(),output=str(OUT))
    def stage(name,**extra):
        state.update(state=name,updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**extra)
        write(OUT/'pipeline_status.json',state);print(name,flush=True)
    def run(argv,log):
        with (OUT/log).open('w') as f:
            subprocess.run(argv,cwd=ROOT,env=env,stdout=f,stderr=subprocess.STDOUT,check=True)
    def train(arm,smoke=False):
        prefix=('smoke_' if smoke else '')+arm
        stage(prefix)
        for name,h in manifest['source_sha256'].items():assert digest(OUT/'source'/name)==h
        argv=[sys.executable,str(OUT/'source/train_smolvla_575_fullft_pcgrad_pair.py'),
            '--mode',arm,'--policy-path',str(PARENT),'--processor-path',str(PROCESSOR),
            '--data-root',str(DATA),'--manifest',str(OUT/'experiment_manifest.json'),
            '--output-dir',str(OUT/prefix),'--steps','12' if smoke else '10000',
            '--microbatch',str(manifest['microbatch']),'--workers',str(manifest['workers'])]
        if smoke:argv+=['--smoke']
        write(OUT/(prefix+'_command.json'),dict(argv=argv))
        run(argv,prefix+'_console.log')
    try:
        stage('waiting_for_original_data')
        while not (DATA/'FULL_DATA_COMPLETE.json').exists():time.sleep(10)
        if shutil.disk_usage(OUT).free<80_000_000_000:raise RuntimeError('Require80GB disk free')
        for arm in ['OFF','GLOBAL']:train(arm,True)
        stage('smoke_validation');controls(True)
        stage('baseline_evaluation')
        run([sys.executable,str(OUT/'source/evaluate_smolvla_575_fullft_pair.py'),'--experiment',str(OUT),'--baseline'], 'baseline_evaluation.log')
        for arm in ['OFF','GLOBAL']:
            train(arm)
            stage('evaluation_'+arm)
            run([sys.executable,str(OUT/'source/evaluate_smolvla_575_fullft_pair.py'),'--experiment',str(OUT),'--arm',arm],arm+'_evaluation.log')
        controls(False)
        assert digest(PARENT/'model.safetensors')==manifest['parent_sha256']
        (OUT/'COMPLETE').write_text('Both fullFT10k arms and fixed diagnostic evaluations completed.\n')
        stage('complete')
    except BaseException as error:
        stage('failed',error=repr(error));raise


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare',action='store_true')
    args=parser.parse_args()
    prepare() if args.prepare else pipeline()
