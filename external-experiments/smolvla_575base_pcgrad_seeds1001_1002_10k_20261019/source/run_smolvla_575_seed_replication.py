#!/usr/bin/env python3
"""Supervise two additional matched575 PCGrad seeds and fixed evaluations."""

import argparse
import copy
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time

ROOT = Path('/home/eslab/lerobot')
BASE = ROOT/'outputs/train/smolvla_575base_original865_fullft_pcgrad_pair_10k_20261019'
NAME = 'smolvla_575base_pcgrad_seeds1001_1002_10k_20261019'
DEFAULT_OUT = Path('/mnt/sda1/lerobot_experiments')/NAME
UNIT = 'smolvla-575-pcgrad-seeds1001-1002-20261019'
SEEDS = [1001,1002]


def write(path,value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2)+'\n'); temporary.replace(path)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(8*1024*1024),b''):
            h.update(block)
    return h.hexdigest()


def command(out,seed,arm,smoke=False):
    manifest = json.loads((out/f'seed{seed}/experiment_manifest.json').read_text())
    folder = out/(f'smoke_seed{seed}_{arm}' if smoke else f'seed{seed}/{arm}')
    argv = [sys.executable,str(out/'source/train_smolvla_575_fullft_pcgrad_pair.py'),
        '--mode',arm,'--policy-path',manifest['parent'],'--processor-path',manifest['processor'],
        '--data-root',manifest['data_root'],'--manifest',str(out/f'seed{seed}/experiment_manifest.json'),
        '--output-dir',str(folder),'--steps','12' if smoke else '10000',
        '--microbatch','4','--workers','4','--seed',str(seed)]
    if smoke:
        argv.append('--smoke')
    return argv


def prepare(out):
    if shutil.disk_usage(out.parent).free < 90*1024**3:
        raise RuntimeError('Require90GiB experiment disk space for all retained checkpoints')
    original = json.loads((BASE/'experiment_manifest.json').read_text())
    trainer = ROOT/'project/scripts/train/train_smolvla_575_fullft_pcgrad_pair.py'
    assert sha(trainer) == original['source_sha256'][trainer.name]
    assert sha(Path(original['parent'])/'model.safetensors') == original['parent_sha256']
    assert (Path(original['data_root'])/'FULL_DATA_COMPLETE.json').exists()
    out.mkdir(parents=True,exist_ok=False); source = out/'source'; source.mkdir()
    paths = [Path(__file__),trainer]
    paths += [ROOT/'project/scripts/tools'/name for name in [
        'evaluate_smolvla_575_fullft_pair.py','evaluate_smolvla_575_axis_losses.py',
        'summarize_smolvla_575_axis_losses.py','summarize_smolvla_575_seed_replication.py',
        'evaluate_smolvla_575_validation_loss.py','probe_smolvla_prompt_conditioning.py',
        'evaluate_smolvla_descent.py','analyze_smolvla_gradient_conflict.py',
        'analyze_smolvla_descent_slot_direction.py','analyze_smolvla_transport_direction.py',
        'probe_smolvla_865_component_rollback.py','diagnose_smolvla_task1_slot_interference.py',
        'evaluate_smolvla_task1_retention.py']]
    for path in paths:
        shutil.copy2(path,source/path.name)
    core = [ROOT/'src/lerobot/policies/smolvla/modeling_smolvla.py',
            ROOT/'src/lerobot/policies/smolvla/smolvlm_with_expert.py',
            ROOT/'src/lerobot/transforms/transforms.py']
    core = [p for p in core if p.exists()]
    hashes = {str(p):sha(p) for p in paths+core}
    plan = dict(name=out.name,status='candidate',seeds=SEEDS,reference_seed=1000,
        reference_experiment=str(BASE.resolve()),parent=original['parent'],parent_sha256=original['parent_sha256'],
        training_steps=10000,reported_checkpoints=[5000,10000],
        actual_saved_checkpoints=original['save_steps'],training_episodes=809,
        within_seed_difference='Only global PCGrad projection ON/OFF. Same batch/augmentation/FM randomness/LR.',
        between_seed_difference='Training RNG seed: sampling, color augmentation and explicit FM noise/time. Same pretrained initialization.',
        primary='10k whole-episode arm5 FM losses for Task1 and originalTask2, all three seeds reported.',
        required_secondary='Both5k/10k: all6/gripper/axis losses, Task1 release error, Task2 descent-phase arm loss and slotward/total FK errors; no favorable checkpoint selection.',
        aggregation='Paired ON/OFF values and mean/sample-SD of paired effects across three training seeds. Evaluation frames/noise draws are not independent training repetitions.',
        limitations=original['limitations'][:-2]+[
            'Three training seeds on one repeatedly examined dataset split; fixed normalizer includes reserved statistics.',
            'Recorded observations/FK commands only; no physical rollout or contact/block success measurement.',
            'Stop each new arm at10k of the original150k schedule. No autonomous extension.'],
        source_files=hashes,frozen_sources={p.name:sha(source/p.name) for p in paths},
        python=sys.executable,systemd_unit=UNIT,upload=False,
        created=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
    write(out/'replication_plan.json',plan)
    for seed in SEEDS:
        folder = out/f'seed{seed}'; folder.mkdir()
        manifest = copy.deepcopy(original)
        manifest.update(name=f'{out.name}_seed{seed}',seed=seed,status='candidate',
            source_sha256=plan['frozen_sources'],replication_reference=str(BASE.resolve()),
            limitations=plan['limitations'])
        write(folder/'experiment_manifest.json',manifest)
        for arm in ['OFF','GLOBAL']:
            write(folder/(arm+'_command.json'),dict(argv=command(out,seed,arm)))
    for arm in ['OFF','GLOBAL']:
        write(out/(f'smoke_seed1001_{arm}_command.json'),dict(argv=command(out,1001,arm,True)))
    (out/'cache').mkdir()
    link = ROOT/'outputs/train'/out.name
    if link.exists() or link.is_symlink():
        raise RuntimeError('Workspace output link already exists')
    link.symlink_to(out,target_is_directory=True)
    write(out/'pipeline_status.json',dict(state='prepared',seeds=SEEDS,output=str(out)))
    print('Prepared',out,flush=True)


def controls(out,seed,smoke=False):
    import numpy as np
    import pandas as pd
    directories = {arm:out/(f'smoke_seed{seed}_{arm}' if smoke else f'seed{seed}/{arm}')
                   for arm in ['OFF','GLOBAL']}
    logs = {arm:pd.read_csv(path/'training_metrics.csv') for arm,path in directories.items()}
    expected = 12 if smoke else 10000
    assert all(len(log)==expected for log in logs.values())
    for key in ['step','n_task1','n_task2','lr','batch_fingerprint','input_fingerprint','fm_fingerprint']:
        assert logs['OFF'][key].equals(logs['GLOBAL'][key]),key
    assert logs['OFF'].loss.iloc[0] == logs['GLOBAL'].loss.iloc[0]
    initial = [json.loads((p/'initial_probe.json').read_text()) for p in directories.values()]
    assert initial[0] == initial[1] == json.loads((BASE/'OFF/initial_probe.json').read_text())
    for arm,path in directories.items():
        assert (path/'COMPLETE').exists()
        assert np.isfinite(logs[arm][['loss','grad_norm']]).all().all()
        actual = json.loads((path/'actual_training_args.json').read_text())
        original = json.loads((BASE/arm/'actual_training_args.json').read_text())
        for key in ['batch_size','microbatch','learning_rate','final_lr','warmup_steps','schedule_steps',
                    'training_episodes','excluded_episodes','trainable_tensors','trainable_elements','precision']:
            assert actual[key] == original[key],(arm,key)
        assert actual['seed'] == seed
    assert logs['OFF'].projected.sum()==0
    projected = int(logs['GLOBAL'].projected.sum())
    probes_differ = json.loads((directories['OFF']/'final_parameter_probe.json').read_text()) != json.loads((directories['GLOBAL']/'final_parameter_probe.json').read_text())
    if projected:
        assert probes_differ
    if not smoke:
        assert projected>0
    if smoke:
        assert all((p/'off_equivalence.json').exists() for p in directories.values())
    else:
        reference = pd.read_csv(BASE/'OFF/training_metrics.csv')
        for key in ['batch_fingerprint','input_fingerprint','fm_fingerprint']:
            assert not logs['OFF'][key].equals(reference[key]),('must differ across seeds',key)
    result = dict(seed=seed,steps=expected,same_batches_augmentation_noise_time_lr=True,
        same_pretrained_initialization=True,initial_loss_identical=True,
        projection_counts={arm:int(log.projected.sum()) for arm,log in logs.items()},
        final_parameter_probes_differ=probes_differ,recipe_matches_reference=True)
    target = out/(f'smoke_seed{seed}_controls.json') if smoke else out/f'seed{seed}/main_controls.json'
    write(target,result)


def pipeline(out):
    plan = json.loads((out/'replication_plan.json').read_text())
    env = os.environ.copy(); env.update(HF_HUB_OFFLINE='1',HF_DATASETS_OFFLINE='1',WANDB_MODE='disabled',
        HF_DATASETS_CACHE=str(out/'cache/datasets'),MPLCONFIGDIR=str(out/'cache/matplotlib'),
        TMPDIR='/mnt/sda1/lerobot_experiments/tmp575_1019',PYTHONUNBUFFERED='1',
        TOKENIZERS_PARALLELISM='false',PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True')
    # Snapshot scripts live outside project/scripts: their relative imports alone
    # cannot discover training helpers. Explicit paths preserve the same modules.
    env['PYTHONPATH'] = os.pathsep.join([str(ROOT/'project/scripts/tools'),
        str(ROOT/'project/scripts/train'),str(ROOT/'src'),env.get('PYTHONPATH','')])
    completed = sum((out/f'seed{seed}'/arm/'COMPLETE').exists() for seed in SEEDS for arm in ['OFF','GLOBAL'])
    state = dict(pid=os.getpid(),output=str(out),seeds=SEEDS,completed_training_runs=completed,total_training_runs=4)
    def stage(name,**kwargs):
        state.update(state=name,updated=time.strftime('%Y-%m-%dT%H:%M:%S%z'),**kwargs)
        write(out/'pipeline_status.json',state); print(json.dumps(state),flush=True)
    def verify():
        for path,digest in plan['source_files'].items():
            assert sha(path)==digest,('Source changed after preparation',path)
        for name,digest in plan['frozen_sources'].items():
            assert sha(out/'source'/name)==digest
    def run(argv,log):
        verify()
        if log.exists():
            log.rename(log.with_name(log.name+'.before_resume_'+time.strftime('%Y%m%d_%H%M%S')))
        with log.open('w') as stream:
            process = subprocess.Popen(argv,cwd=ROOT,env=env,stdout=stream,stderr=subprocess.STDOUT)
            state.update(child_pid=process.pid,log=str(log)); stage(state['state'])
            code = process.wait()
        if code:
            raise RuntimeError(f'Stage failed with exit{code}; see {log}')
    try:
        stage('preflight')
        if shutil.disk_usage(out).free < 90*1024**3:
            raise RuntimeError('Require90GiB experiment disk space')
        assert sha(Path(plan['parent'])/'model.safetensors')==plan['parent_sha256']
        for tool in ['evaluate_smolvla_575_fullft_pair.py','evaluate_smolvla_575_axis_losses.py',
                     'summarize_smolvla_575_axis_losses.py','summarize_smolvla_575_seed_replication.py']:
            stage('evaluation_import_preflight',tool=tool)
            run([sys.executable,str(out/'source'/tool),'--help'],out/(tool+'.import_preflight.log'))
        for arm in ['OFF','GLOBAL']:
            if not (out/f'smoke_seed1001_{arm}/COMPLETE').exists():
                stage('smoke',seed=1001,arm=arm)
                run(command(out,1001,arm,True),out/f'smoke_seed1001_{arm}_console.log')
        controls(out,1001,True)
        for seed in SEEDS:
            folder = out/f'seed{seed}'
            for arm in ['OFF','GLOBAL']:
                if shutil.disk_usage(out).free < 30*1024**3:
                    raise RuntimeError('Require30GiB remaining experiment disk space')
                if (folder/arm/'COMPLETE').exists():
                    finished = json.loads((folder/arm/'status.json').read_text())
                    actual = json.loads((folder/arm/'actual_training_args.json').read_text())
                    assert finished['step']==10000 and finished['state']=='complete'
                    assert actual['seed']==seed and actual['mode']==arm
                    stage('retaining_completed_training',seed=seed,arm=arm)
                else:
                    stage('training',seed=seed,arm=arm)
                    run(command(out,seed,arm),folder/(arm+'_console.log'))
                    state['completed_training_runs'] += 1
                stage('fk_evaluation',seed=seed,arm=arm)
                if not (folder/'evaluation'/(arm+'_COMPLETE')).exists():
                    run([sys.executable,str(out/'source/evaluate_smolvla_575_fullft_pair.py'),
                         '--experiment',str(folder),'--arm',arm],folder/(arm+'_evaluation.log'))
            stage('pair_controls',seed=seed)
            controls(out,seed)
            current = json.loads((folder/'evaluation/fixed_evaluation_plan.json').read_text())
            previous = json.loads((BASE/'evaluation/fixed_evaluation_plan.json').read_text())
            assert current['groups']==previous['groups']
            stage('axis_fm_evaluation',seed=seed)
            if not (folder/'evaluation_axis/COMPLETE').exists():
                run([sys.executable,str(out/'source/evaluate_smolvla_575_axis_losses.py'),
                     '--experiment',str(folder),'--output-dir',str(folder/'evaluation_axis')],folder/'axis_evaluation.log')
            stage('axis_phase_summary',seed=seed)
            if not (folder/'evaluation_axis/ANALYSIS_COMPLETE').exists():
                run([sys.executable,str(out/'source/summarize_smolvla_575_axis_losses.py'),
                     '--experiment',str(folder),'--output-dir',str(folder/'evaluation_axis')],folder/'axis_summary.log')
        stage('three_seed_aggregation',seed=None,arm=None)
        run([sys.executable,str(out/'source/summarize_smolvla_575_seed_replication.py'),
             '--experiment',str(out)],out/'aggregation.log')
        assert sha(Path(plan['parent'])/'model.safetensors')==plan['parent_sha256']
        (out/'COMPLETE').write_text('Both additional matched seeds and three-seed fixed evaluation complete.\n')
        stage('complete')
    except BaseException as error:
        stage('failed',error=repr(error)); raise


def main():
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument('--prepare',action='store_true'); group.add_argument('--run',action='store_true')
    group.add_argument('--launch',action='store_true')
    p.add_argument('--output-root',type=Path,default=DEFAULT_OUT)
    args = p.parse_args(); out = args.output_root.resolve()
    if args.run:
        pipeline(out); return
    prepare(out)
    if args.launch:
        uv = shutil.which('uv')
        assert uv
        argv = ['systemd-run','--user','--unit',UNIT,'--description=Matched SmolVLA575 PCGrad seeds1001/1002',
            '--property=WorkingDirectory='+str(ROOT),'--property=Restart=no',
            '--property=StandardOutput=append:'+str(out/'pipeline.log'),
            '--property=StandardError=append:'+str(out/'pipeline.log'),
            '--setenv=UV_CACHE_DIR=/tmp/uv-cache',uv,'run','--no-project','--python',sys.executable,
            'python',str(out/'source'/Path(__file__).name),'--run','--output-root',str(out)]
        write(out/'service_command.json',dict(argv=argv))
        subprocess.run(argv,check=True,cwd=ROOT)
        print('Launched systemd user unit:',UNIT,flush=True)


if __name__=='__main__':
    main()
