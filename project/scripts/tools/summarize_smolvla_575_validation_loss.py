#!/usr/bin/env python3
"""Combine reserved-episode FM curves with already computed command/FK errors."""

import argparse
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from evaluate_smolvla_575_validation_loss import PAIR, summarize


def paired_fk(episodes):
    rows = []
    for arm in ['OFF', 'GLOBAL']:
        m = episodes[episodes.model == arm+'_005000'].merge(
            episodes[episodes.model == arm+'_010000'],
            on=['source', 'task', 'protocol', 'episode', 'color'], suffixes=('_5k', '_10k'),
            validate='one_to_one')
        for key, group in m.groupby(['source', 'task', 'protocol']):
            for metric in ['positive_slot_mm', 'planar_rmse_mm', 'slot_ge10_3frames']:
                if key[1] == 'Task1' and metric != 'planar_rmse_mm':
                    continue
                group = group.assign(delta=group[metric+'_10k']-group[metric+'_5k'])
                blocks = [group.groupby('episode').delta.mean().to_numpy()] if key[0] == 'clean' else [
                    g.delta.to_numpy() for _, g in group.groupby('color')]
                rng = np.random.default_rng(20261019)
                boot = np.mean([v[rng.integers(len(v), size=(5000, len(v)))].mean(1) for v in blocks], axis=0)
                rows.append(dict(arm=arm, source=key[0], task=key[1], protocol=key[2], metric=metric,
                    delta_10k_minus_5k=float(np.mean([v.mean() for v in blocks])),
                    ci_low=float(np.quantile(boot, .025)), ci_high=float(np.quantile(boot, .975))))
    return pd.DataFrame(rows)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir', type=Path, required=True)
    args = p.parse_args(); out = args.output_dir
    assert (out/'COMPLETE').exists()
    manifest = json.loads((PAIR/'experiment_manifest.json').read_text())
    audits = json.loads((out/'validation.json').read_text())
    assert len(audits) == 7 and len({v['input_fingerprint'] for v in audits.values()}) == 1
    assert all(v['unchanged'] and v['native_forward_max_abs'] < 1e-6 and v['repeat_max_abs'] == 0
               for v in audits.values())
    contexts = json.loads((out/'contexts.json').read_text())
    metadata = pd.read_parquet(Path(manifest['data_root'])/'meta/episodes/chunk-000/file-000.parquet').set_index('episode_index')
    full = pd.read_csv(out/'sample_losses.csv')
    assert set(full.episode) == set(manifest['excluded_episodes'])
    assert not full.duplicated(['model', 'context', 'noise_draw']).any()
    duplicate_error = 0.
    for label, group in full.groupby('model'):
        assert len(group) == len(contexts)*4
        assert group.groupby('context').noise_draw.nunique().eq(4).all()
        expected = np.array([min(50, int(metadata.loc[r.episode].dataset_to_index)-r.index)*6
                             for r in group.itertuples()])
        assert np.array_equal(expected, group.valid_axes.to_numpy())
        assert np.isfinite(group[['fm_loss', 'focused_fm_loss']]).all().all()
        spread = group.groupby(['index', 'noise_draw']).fm_loss.agg(['min', 'max'])
        duplicate_error = max(duplicate_error, float((spread['max']-spread['min']).max()))
    assert duplicate_error < 1e-5, duplicate_error
    for arm in ['OFF', 'GLOBAL']:
        actual = json.loads((PAIR/arm/'actual_training_args.json').read_text())
        assert not set(actual['training_episodes']) & set(full.episode)
    (out/'independent_checks.json').write_text(json.dumps(dict(
        models=7, samples=len(full), contexts=len(contexts), reserved_physical_episodes=56,
        same_inputs_all_models=True, native_forward_parity=True, weights_unchanged=True,
        valid_action_counts_match_dataset_episode_bounds=True, training_episode_overlap=0,
        duplicate_observation_full_loss_max_abs=duplicate_error,
        note='Clean parent exposure and fixed normalizer statistics remain the documented limitations.'), indent=2)+'\n')
    # Current summarizer clusters all Clean colors within their physical episode.
    summarize(out)
    shutil.copy2(__file__, out/'summary_source.py')
    shutil.copy2(Path(__file__).with_name('evaluate_smolvla_575_validation_loss.py'), out/'final_evaluation_source.py')
    fm = pd.read_csv(out/'loss_summary.csv')
    fk = pd.read_csv(PAIR/'evaluation/summary_macro.csv')
    episode_fk = pd.read_csv(PAIR/'evaluation/episode_scores.csv')
    paired_fk(episode_fk).to_csv(out/'paired_fk_5k_10k.csv', index=False)
    # FK aggregate source/phase/color weighting matches previous evaluation exactly.
    learning = fm.merge(fk, on=['model', 'source', 'task', 'protocol'], how='outer', validate='one_to_one')
    learning.to_csv(out/'combined_learning_curves.csv', index=False)
    fm_index = fm.set_index(['model', 'source', 'task', 'protocol'])
    advantages = {}
    for source, task in [('Task1_branch', 'Task1'), ('Original865_Task2', 'Task2')]:
        off = float(fm_index.loc[('OFF_010000', source, task, 'uniform_episode'), 'fm_loss'])
        on = float(fm_index.loc[('GLOBAL_010000', source, task, 'uniform_episode'), 'fm_loss'])
        advantages[task] = dict(off=off, on=on, on_relative_reduction_percent=100*(off-on)/off)
    (out/'decision.json').write_text(json.dumps(dict(
        additional_training_started=False,
        decision='Do not extend this recipe now for the goal of reducing Task2 descent slotward bias.',
        positive_finding='ON10k has lower whole-episode Task1 and Task2 reserved-episode FM losses than OFF10k; retain this as a preliminary optimization result.',
        whole_episode_loss_advantages=advantages,
        rationale='Both arms have higher Task2 descent planar error at10k than5k; ON10k has higher descent-prefix FM loss and positive slotward error than OFF10k. Lower aggregate FM loss does not establish improvement of the target failure mode.',
        scope='This is a resource/next-experiment decision, not proof of convergence, universal PCGrad ineffectiveness, future-step outcomes or physical failure.',
        limitations='One training seed; repeatedly inspected diagnostic episodes; fixed865 normalizer includes their statistics, and575 parent may have seen Clean episodes. No physical rollout.',
        reproducibility='Identical observations/explicit FM noise/time/processor across all7 models. See independent_checks.json and paired_loss_changes.csv.'), indent=2)+'\n')
    train = []
    for arm in ['OFF', 'GLOBAL']:
        logs = pd.read_csv(PAIR/arm/'training_metrics.csv')
        for step in [1000, 5000, 10000]:
            g = logs[(logs.step > step-500) & (logs.step <= step)]
            train.append(dict(arm=arm, step=step, mean_last500_mixed_training_loss=float(g.loss.mean()),
                lr=float(g.iloc[-1].lr), projection_fraction=float(g.projected.mean())))
    pd.DataFrame(train).to_csv(out/'training_loss_context.csv', index=False)
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(2, 3, figsize=(15, 8), constrained_layout=True)
    specifications = [
        ('Task1_branch', 'Task1', 'uniform_episode', 'fm_loss', 'Task1 whole-episode FM loss'),
        ('Original865_Task2', 'Task2', 'uniform_episode', 'fm_loss', 'Original Task2 whole-episode FM loss'),
        ('Original865_Task2', 'Task2', 'full_descent_refresh', 'focused_fm_loss', 'Task2 descent FM loss (first5 commands)'),
        ('Task1_branch', 'Task1', 'release_chunk', 'planar_rmse_mm', 'Task1 release planar RMSE'),
        ('Original865_Task2', 'Task2', 'full_descent_refresh', 'positive_slot_mm', 'Task2 mean positive slotward error'),
        ('Original865_Task2', 'Task2', 'full_descent_refresh', 'planar_rmse_mm', 'Task2 descent planar RMSE')]
    for ax, (source, task, protocol, metric, title) in zip(axes.flat, specifications, strict=True):
        part = learning[(learning.source == source) & (learning.task == task) & (learning.protocol == protocol)]
        for arm, label, color in [('OFF', 'PCGrad OFF', '#2878b5'), ('GLOBAL', 'PCGrad ON', '#d76b24')]:
            labels = ['BASE575'] + [f'{arm}_{s:06d}' for s in [1000, 5000, 10000]]
            values = part.set_index('model').reindex(labels)[metric].to_numpy()
            ax.plot([0, 1000, 5000, 10000], values, 'o-', label=label, color=color)
        ax.set_title(title, fontsize=10); ax.set_xlabel('Training steps')
        ax.set_ylabel('FM MSE' if metric.endswith('loss') else 'mm')
        if metric.endswith('loss'):
            ax.set_yscale('log')
        ax.grid(alpha=.25); ax.set_xticks([0, 1000, 5000, 10000], ['0', '1k', '5k', '10k'])
    axes[0, 0].legend()
    fig.suptitle('Matched575 full-FT: fixed reserved episodes; lower is closer to demonstrations\n'
        'FM loss and iteratively sampled command errors measure different properties. No physical success measurement.', fontsize=11)
    fig.savefig(out/'validation_and_fk_curves.png', dpi=170)
    fig.savefig(out/'validation_and_fk_curves.pdf'); plt.close(fig)
    for source, task, protocol in [('Task1_branch', 'Task1', 'uniform_episode'),
        ('Original865_Task2', 'Task2', 'uniform_episode'),
        ('Original865_Task2', 'Task2', 'full_descent_refresh')]:
        part = fm[(fm.source == source) & (fm.task == task) & (fm.protocol == protocol)]
        print(source, task, protocol)
        print(part[['model', 'fm_loss', 'focused_fm_loss']].to_string(index=False))
    print('Task2 descent FK5k->10k:')
    changes = paired_fk(episode_fk)
    print(changes[(changes.source == 'Original865_Task2') & (changes.protocol == 'full_descent_refresh')].to_string(index=False))


if __name__ == '__main__':
    main()
