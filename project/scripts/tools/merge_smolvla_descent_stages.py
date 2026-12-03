#!/usr/bin/env python3
"""Reuse matching baseline forecasts for a fixed subset stage comparison."""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    parser.add_argument('baseline_dir', type=Path)
    args = parser.parse_args()
    out, baseline = args.output_dir, args.baseline_dir
    if not (out/'COMPLETE').exists():
        raise ValueError('New-model inference is not complete')
    if (out/'baseline_reuse.json').exists():
        raise ValueError('Baselines already merged')
    manifest = json.loads((out/'manifest.json').read_text())
    original = json.loads((baseline/'manifest.json').read_text())
    def key(p):
        return p['segment_id'], p['frame'], p['seed']
    lookup = {key(p): i for i,p in enumerate(original['plan'])}
    indices = np.array([lookup[key(p)] for p in manifest['plan']])
    for context, i in zip(manifest['plan'], indices, strict=True):
        assert context == original['plan'][int(i)]
    data = pd.read_csv(out/'predictions.csv', dtype={'model':str}, low_memory=False)
    prior = pd.read_csv(baseline/'predictions.csv', dtype={'model':str}, low_memory=False)
    baseline_specs = {v.split('=',1)[0]:v for v in original['config']['model']}
    new_specs = {v.split('=',1)[0]:v for v in manifest['config']['model']}
    reused = []
    for label in baseline_specs:
        rows = prior[prior.model == label].iloc[indices].copy()
        assert rows.seed.tolist() == [p['seed'] for p in manifest['plan']]
        reused.append(rows)
        raw = np.load(baseline/f'{label}_actions.npy', mmap_mode='r')
        np.save(out/f'{label}_actions.npy', raw[indices])
    combined = pd.concat(reused+[data], ignore_index=True)
    combined.to_csv(out/'predictions_with_baselines.csv',index=False)
    (out/'predictions.csv').rename(out/'new_model_predictions.csv')
    (out/'predictions_with_baselines.csv').rename(out/'predictions.csv')
    manifest['new_inference_models'] = manifest['config']['model']
    specs = baseline_specs | new_specs
    manifest['config']['model'] = [specs[label] for label in ['865','822','initial_PCGrad','725','755_ON','755_OFF']]
    manifest['baseline_reuse'] = dict(source=str(baseline), source_plan_indices=indices.tolist())
    manifest['stage_comparison_limitation'] = 'Stages differ in training data, sampling, LR, and number of updates. Only 755 ON/OFF isolates projection.'
    (out/'manifest.json').write_text(json.dumps(manifest,indent=2))
    (out/'baseline_reuse.json').write_text(json.dumps(dict(baselines=list(baseline_specs),contexts_per_model=len(indices),
        total_models=len(specs),exact_context_and_noise_seed_reuse=True),indent=2))
    print('Merged',len(combined),'forecasts across',len(specs),'models')


if __name__ == '__main__':
    main()
