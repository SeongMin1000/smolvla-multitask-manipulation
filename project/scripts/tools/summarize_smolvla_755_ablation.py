#!/usr/bin/env python3
"""Validate and visualize the paired 755 action-prediction evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from evaluate_smolvla_755_ablation import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('output_dir', type=Path)
    args = parser.parse_args()
    out = args.output_dir
    if not (out / 'COMPLETE').is_file():
        raise ValueError('Evaluation is not complete')
    df = pd.read_csv(out / 'predictions.csv')
    manifest = json.loads((out / 'manifest.json').read_text())
    labels = [m.split('=', 1)[0] for m in manifest['config']['model']]
    expected = len(manifest['plan'])
    key = ['source', 'task', 'phase', 'episode', 'color', 'anchor', 'repeat', 'seed', 'frame', 'horizon']
    assert np.isfinite(df[['arm_rmse_deg', 'arm_mae_deg', 'gripper_mae_deg', 'pan_bias_deg']]).all().all()
    assert not df.duplicated(['model'] + key).any()
    reference = None
    for label in labels:
        part = df[df.model == label]
        assert len(part) == expected
        values = part[key].reset_index(drop=True)
        if reference is None:
            reference = values
        else:
            assert values.equals(reference)
        predictions = np.load(out / f'{label}_actions.npz')['predictions']
        assert predictions.shape == (expected, 50, 6)
        assert np.isfinite(predictions).all()
    summarize(out)
    # Keep the actual generation script and separately record the final statistics code.
    stats_code = Path(__file__).with_name('evaluate_smolvla_755_ablation.py').read_bytes()
    (out / 'statistics_code.py').write_bytes(stats_code)
    (out / 'validation.json').write_text(json.dumps({
        'models': labels, 'chunks_per_model': expected, 'total_chunks': len(df),
        'paired_contexts_and_seeds_identical': True, 'all_predictions_finite': True,
        'statistics_code_sha256': hashlib.sha256(stats_code).hexdigest(),
        'confidence_interval': '5000 paired physical-episode bootstrap draws; Clean colors clustered by physical episode; branch color-stratified.',
        'training_seed_count': 1, 'held_out': False, 'closed_loop': False,
    }, indent=2))
    macro = pd.read_csv(out / 'summary_macro.csv')
    colors = pd.read_csv(out / 'summary_by_color.csv')
    cells = macro[['source', 'task', 'phase']].drop_duplicates().to_records(index=False)
    palette = {'865': '#64748b', '755_ON': '#7c3aed', '755_OFF': '#f97316'}
    fig, axes = plt.subplots(4, 2, figsize=(14, 15), constrained_layout=True)
    for ax, (source, task, phase) in zip(axes.flat, cells, strict=True):
        part = colors[(colors.source == source) & (colors.task == task) & (colors.phase == phase)]
        for i, label in enumerate(labels):
            values = part[part.model == label].set_index('color').loc[['Red', 'Yellow', 'Wood', 'Green', 'Blue']].arm_rmse_deg
            ax.bar(np.arange(5)+(i-1)*.25, values, width=.25, color=palette[label], label=label)
        ax.set_xticks(np.arange(5), ['Red', 'Yellow', 'Wood', 'Green', 'Blue'])
        ax.set_ylabel('Arm RMSE (degrees)')
        ax.set_title(f'{source} / {task} / {phase}')
        ax.set_ylim(bottom=0)
        ax.grid(axis='y', alpha=.2)
    axes.flat[0].legend()
    fig.suptitle('In-sample recorded-observation action prediction; lower RMSE is better', fontsize=16)
    fig.savefig(out / 'action_error_by_color.png', dpi=150)
    fig.savefig(out / 'action_error_by_color.pdf')
    plt.close(fig)
    paired = pd.read_csv(out / 'paired_comparisons.csv')
    pair = paired[(paired.left == '755_ON') & (paired.right == '755_OFF')].copy()
    names = pair.source + ' / ' + pair.task + ' / ' + pair.phase
    fig, ax = plt.subplots(figsize=(12, 6), constrained_layout=True)
    delta = pair.delta_left_minus_right.to_numpy()
    ax.errorbar(delta, np.arange(len(pair)), xerr=np.stack([delta-pair.ci_low, pair.ci_high-delta]),
                fmt='o', color='#7c3aed', capsize=4)
    ax.axvline(0, color='black', linewidth=1)
    ax.set_yticks(np.arange(len(pair)), names)
    ax.invert_yaxis()
    ax.set_xlabel('755 ON minus OFF arm RMSE (degrees); negative favors ON')
    ax.set_title('Paired episode bootstrap 95% CI; one training seed, in-sample evaluation')
    fig.savefig(out / 'paired_on_minus_off.png', dpi=150)
    fig.savefig(out / 'paired_on_minus_off.pdf')
    plt.close(fig)
    print(macro.pivot(index=['source', 'task', 'phase'], columns='model', values='arm_rmse_deg').to_string())
    print(pair[['source', 'task', 'phase', 'percent_change', 'ci_low', 'ci_high']].to_string(index=False))


if __name__ == '__main__':
    main()
