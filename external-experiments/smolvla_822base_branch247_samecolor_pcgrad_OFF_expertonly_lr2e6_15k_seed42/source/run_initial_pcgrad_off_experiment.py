#!/usr/bin/env python3
"""Reconstruct the recorded initial PCGrad run, disable projection, then evaluate."""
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
import yaml

ROOT = Path('/home/eslab/lerobot')
REFERENCE = ROOT/'outputs/train/smolvla_822base_branch247_samecolor_pcgrad_expertonly_lr2e6_15k'
PRIOR = ROOT/'outputs/descent_stages_822_initial_pcgrad_725_v2_20261015'
BASE = Path('/home/eslab/.cache/huggingface/hub/models--eslab1234--smolvla_multitask_5blocks_v3_822ep_from865_expertonly_b32_lr5e6_50k/snapshots/e264e0377f624932b8cf43679cc2afd278dfc2bf')
NAME = 'smolvla_822base_branch247_samecolor_pcgrad_OFF_expertonly_lr2e6_15k_seed42'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(4*1024*1024), b''):
            h.update(block)
    return h.hexdigest()


def write(path, value):
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    os.chdir(ROOT)
    os.environ.update(HF_HUB_OFFLINE='1', HF_DATASETS_OFFLINE='1', WANDB_MODE='disabled',
                      PYTHONUNBUFFERED='1', PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
                      MPLCONFIGDIR='/tmp/smolvla-descent-mpl')
    status = dict(state='preparing', started_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'), pid=os.getpid())

    def stage(name):
        status.update(state=name, updated_at=time.strftime('%Y-%m-%dT%H:%M:%S%z'))
        write(out/'status.json', status)
        print(name, flush=True)

    try:
        stage('preparing')
        if shutil.disk_usage(out).free < 15_000_000_000:
            raise RuntimeError('At least 15GB free space is required')
        original_config = REFERENCE/'wandb/run-20260927_022409-ppymkx6g/files/config.yaml'
        recorded = yaml.safe_load(original_config.read_text())
        config = {k: v['value'] for k, v in recorded.items() if k != '_wandb'}
        assert config['steps'] == 15000 and config['seed'] == 42 and config['use_pcgrad']
        identity = json.loads((PRIOR/'822_base_identity.json').read_text())
        assert sha(BASE/'model.safetensors') in str(identity)
        changes = dict(policy_path=str(BASE), job_name=NAME, output_dir=str(out),
                       use_pcgrad=False, use_wandb=False, push_to_hub=False, hub_repo_id=f'eslab1234/{NAME}')
        run_config = config | changes
        source = out/'source'
        source.mkdir()
        files = [ROOT/'project/scripts/train/train_smolvla_same_color_pcgrad.py',
                 ROOT/'project/scripts/tools/evaluate_smolvla_descent.py',
                 ROOT/'project/scripts/tools/summarize_smolvla_descent.py',
                 ROOT/'project/scripts/tools/analyze_smolvla_gradient_conflict.py',
                 ROOT/'project/scripts/tools/analyze_smolvla_transport_direction.py', Path(__file__).resolve()]
        for f in files:
            shutil.copy2(f, source/f.name)
        shutil.copy2(original_config, out/'reference_on_config.yaml')
        train_args = [sys.executable, str(source/'train_smolvla_same_color_pcgrad.py')]
        for key, value in run_config.items():
            if value is not None:
                train_args += ['--'+key.replace('_','-'), str(value).lower() if isinstance(value, bool) else str(value)]
        manifest = dict(reference_on=str(REFERENCE), recorded_on_config=config, off_config=run_config,
                        intentional_changes=changes, base_weights_sha256=sha(BASE/'model.safetensors'),
                        source_sha256={f.name: sha(source/f.name) for f in files},
                        train_argv=train_args, note='No data split change: match historical ON training exactly; evaluation is recorded-observation prediction, not robot rollout.')
        write(out/'experiment_manifest.json', manifest)
        link = ROOT/'outputs/train'/NAME
        if link.exists() or link.is_symlink():
            raise RuntimeError(f'Refusing to replace existing path {link}')
        link.symlink_to(out, target_is_directory=True)
        stage('training')
        subprocess.run(train_args, check=True)
        stage('checking_training_controls')
        on = pd.read_csv(REFERENCE/'training_metrics.csv')
        off = pd.read_csv(out/'training_metrics.csv')
        assert len(off) == len(on) == 15000
        assert np.array_equal(on.color, off.color)
        assert np.array_equal(on.lr, off.lr)
        assert off.projection_applied.sum() == 0
        first_conflict = int(on.loc[on.projection_applied == 1, 'step'].iloc[0])
        early = off.step <= first_conflict
        controls = dict(steps=15000, identical_color_sequence=True, identical_lr_sequence=True,
                        off_projection_count=0, on_first_projection_step=first_conflict,
                        initial_loss_max_abs_difference=float(np.max(np.abs(on.loc[early,'loss_total']-off.loc[early,'loss_total']))),
                        limitation='Training logs record colors, not every sampled frame index; initial losses also checked as a reproducibility diagnostic.')
        for filename in ['policy_preprocessor_step_5_normalizer_processor.safetensors',
                         'policy_postprocessor_step_0_unnormalizer_processor.safetensors']:
            assert sha(out/'checkpoints/015000/pretrained_model'/filename) == sha(REFERENCE/'checkpoints/015000/pretrained_model'/filename)
        controls['identical_saved_normalizers'] = True
        write(out/'training_control_check.json', controls)
        evaluation = out/'evaluation'
        stage('evaluating')
        subprocess.run([sys.executable, str(source/'evaluate_smolvla_descent.py'),
                        '--model', f'initial_PCGrad_OFF={out}/checkpoints/015000/pretrained_model',
                        '--output-dir', str(evaluation), '--plan-from', str(PRIOR/'manifest.json'),
                        '--clean-episodes', '20', '--stride', '5', '--batch-size', '32', '--device', 'cuda'], check=True)
        new_manifest = json.loads((evaluation/'manifest.json').read_text())
        prior_manifest = json.loads((PRIOR/'manifest.json').read_text())
        assert new_manifest['plan'] == prior_manifest['plan']
        prior_rows = pd.read_csv(PRIOR/'predictions.csv', dtype={'model':str}, low_memory=False)
        new_rows = pd.read_csv(evaluation/'predictions.csv', dtype={'model':str}, low_memory=False)
        assert len(new_rows) == len(new_manifest['plan'])
        for spec in prior_manifest['config']['model']:
            label = spec.split('=',1)[0]
            shutil.copy2(PRIOR/f'{label}_actions.npy', evaluation/f'{label}_actions.npy')
        (evaluation/'predictions.csv').rename(evaluation/'off_predictions.csv')
        pd.concat([prior_rows,new_rows], ignore_index=True).to_csv(evaluation/'predictions.csv', index=False)
        new_manifest['config']['model'] = prior_manifest['config']['model'] + new_manifest['config']['model']
        new_manifest['baseline_reuse'] = dict(source=str(PRIOR), exact_contexts_and_seeds=True)
        new_manifest['matched_initial_pcgrad_control'] = controls
        write(evaluation/'manifest.json', new_manifest)
        stage('summarizing')
        subprocess.run([sys.executable, str(source/'summarize_smolvla_descent.py'), str(evaluation)], check=True)
        comparisons = pd.read_csv(evaluation/'paired_comparisons.csv',dtype={'left':str,'right':str})
        comparisons[(comparisons.left == 'initial_PCGrad') & (comparisons.right == 'initial_PCGrad_OFF')].to_csv(evaluation/'initial_pcgrad_on_off_comparison.csv',index=False)
        stage('complete')
    except BaseException as error:
        status['error'] = repr(error)
        stage('failed')
        raise


if __name__ == '__main__':
    main()
