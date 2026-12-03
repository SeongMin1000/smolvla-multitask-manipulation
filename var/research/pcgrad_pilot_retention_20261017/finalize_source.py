import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path('/home/eslab/lerobot')
out = ROOT/'var/research/pcgrad_pilot_retention_20261017'
experiment = ROOT/'outputs/train/smolvla_865base_branch247_split25_fp32_pcgrad_pilot_1000step_seed42_20261016'
long = pd.read_csv(out/'summary_color_macro.csv')
short = pd.read_csv(out/'release_refresh/summary_color_macro.csv')
arms = ['BASE','OFF','GLOBAL','MODULE']
rows = []
for name,frame,opening_frames in [('original_release_minus47',long,'48-50, variable'),
                                 ('refreshed_release_minus5',short,'6-8, variable')]:
    for arm in arms:
        sub = frame[(frame.arm == arm)&(frame.step == (0 if arm == 'BASE' else 1000))]
        def pick(task,split):
            r = sub[(sub.task == task)&(sub.pilot_split == split)]
            assert len(r) == 1
            return r.iloc[0]
        placement = pick('T2','pilot_validation')
        clean = pick('T2','clean_reference')
        task1 = pick('T1','clean_reference')
        rows.append(dict(protocol=name,arm=arm,step=0 if arm=='BASE' else 1000,
            T2_placement_validation_rmse_mm=placement.planar_rmse_mm,
            T2_clean_rmse_mm=clean.planar_rmse_mm,
            T1_clean_rmse_mm=task1.planar_rmse_mm,
            T2_clean_contains_open_rate=clean.contains_open,
            T2_clean_contains_open25_rate=clean.contains_open_25,
            T2_clean_gt_contains_open_rate=clean.gt_contains_open_35 if name.startswith('original') else clean.gt_contains_open,
            T2_clean_peak_ge10_rate=clean.near_over10 if name.startswith('original') else clean.over10,
            opening_window_frames=opening_frames))
main = pd.DataFrame(rows)
main.to_csv(out/'main_comparison.csv',index=False)
fig,axes = plt.subplots(2,3,figsize=(13,7),constrained_layout=True)
palette = ['#6b7280','#2563eb','#ea580c','#7c3aed']
metrics = [('T2_placement_validation_rmse_mm','Task2: Placement validation','Planar RMSE (mm)',1),
           ('T2_clean_rmse_mm','Task2: existing Clean','Planar RMSE (mm)',1),
           ('T2_clean_contains_open_rate','Task2: existing Clean','Opening within forecast (%)',100)]
for row,(protocol,title) in enumerate([
        ('original_release_minus47','Original: input ~1.57s before GT opening; score final15 commands'),
        ('refreshed_release_minus5','Refreshed: input ~0.17s before GT opening; score first6 commands')]):
    sub = main[main.protocol == protocol].set_index('arm').reindex(arms)
    for col,(metric,label,ylabel,factor) in enumerate(metrics):
        ax = axes[row,col]; values = sub[metric]*factor
        ax.bar(arms,values,color=palette)
        for x,value in enumerate(values):
            ax.text(x,value,f'{value:.2f}',ha='center',va='bottom',fontsize=9)
        ax.set_title(label); ax.set_ylabel(ylabel); ax.grid(axis='y',alpha=.2)
        ax.set_ylim(0,100 if col==2 else max(values)*1.25)
        ax.set_xlabel(title if col==1 else '')
fig.suptitle('865-base pilot: opening windows differ between protocols; compare models within each row\nURDF command forecasts on recorded observations; no robot success claims')
fig.savefig(out/'main_comparison.png',dpi=160);fig.savefig(out/'main_comparison.pdf');plt.close(fig)

# Independently check every short-forecast gripper statistic against the raw
# saved action arrays. Joint geometry has separate analytic FK validation.
plan = json.loads((out/'release_refresh/manifest.json').read_text())['plan']
scores = pd.read_csv(out/'release_refresh/forecast_scores.csv')
for arm in arms:
    step = 0 if arm == 'BASE' else 1000
    predictions = np.load(out/f'release_refresh/{arm}_{step:06d}_actions.npy',mmap_mode='r')
    actual = scores[scores.arm == arm].sort_values('context_id')
    expected = [int((p[:item['horizon'],5]>=35).any()) for p,item in zip(predictions,plan,strict=True)]
    assert np.array_equal(actual.contains_open,expected)
    assert np.isfinite(predictions).all()
old_identities = json.loads((experiment/'evaluation/checkpoint_identities.json').read_text())
fresh_validation = json.loads((out/'release_refresh/validation.json').read_text())
assert all(identity['sha256'] == old_identities[key]['sha256']
           for key,identity in fresh_validation['checkpoint_identities'].items())
long_validation = json.loads((out/'validation.json').read_text())
for name,digest in long_validation['forecast_input_sha256'].items():
    assert hashlib.sha256((experiment/'evaluation'/name).read_bytes()).hexdigest() == digest
paired = pd.read_csv(out/'release_refresh/paired_comparisons.csv')
focus = paired[(paired.candidate=='OFF')&(paired.reference=='BASE')&
               (paired.task=='T2')&(paired.pilot_split!='pilot_train')&
               paired.metric.isin(['planar_rmse_mm','contains_open'])]
findings = dict(date_local='2026-10-17',timezone='Asia/Seoul',
    completed=['Ten existing saved forecast sets rescored:8690 forecasts,441 segments per model.',
               'Four checkpoints freshly evaluated using recorded observations5 frames before demonstration opening.',
               'All1000 training batch fingerprints independently reconstructed for all3 arms.',
               'Four analytical metric/cluster-bootstrap unit checks passed.'],
    comparison=main.to_dict('records'),short_forecast_paired_OFF_minus_BASE=focus.to_dict('records'),
    independent_checks=dict(all_saved_original_predictions_unchanged=True,
                            fresh_checkpoint_hashes_match_original_evaluation=True,
                            all_3476_short_forecast_opening_indicators_recomputed=True),
    interpretation=[
        'PCGrad/global/module has no consistent practical advantage on the measured placement and release diagnostics.',
        'Placement-only fine-tuning improves long-horizon Task2 Placement prediction but worsens existing Clean command prediction and opening timing.',
        'Refreshing the recorded observation reduces absolute errors and narrows the Placement gain; the short-horizon OFF-vs865 validation interval includes zero.',
        'Existing Clean opening suppression persists with refreshed input and a lower command threshold; it is not solely a threshold35 or long-forecast artifact.',
        'All new arms share this tradeoff. It is not evidence that PCGrad caused the regression.',
        'Changed spatial demonstration goals mean Clean geometric regression alone is not proof of unintended forgetting; gripper timing is separately affected.',
        'Opening targets are included in actual training batches:Task2 open>=35 positions4.366%of valid targets. This does not identify the cause or prove inadequate weighting.'
    ],
    next_step='Before another PCGrad run, inspect and control release timing/phase weighting and compatible Clean replay. Define both Placement adaptation and existing behavior retention as endpoints. Do not mix contradictory old/new hover targets without explicit treatment.',
    limits=['No robot rollout or physical success/failure inference.',
            'GT release timing is used to choose diagnostic inputs; no deployable timing oracle is claimed.',
            'Finite-forecast no-opening events are censored, not permanent failures.',
            'Within-pilot heldout episodes may overlap parent training; one seed and selected Clean episodes.',
            'Exploratory bootstrap intervals do not include training/calibration uncertainty or multiplicity correction.'])
(out/'findings.json').write_text(json.dumps(findings,indent=2)+'\n')
opening = pd.read_csv(out/'release_refresh/full50_opening_position_summary.csv')
opening = opening[(opening.task=='T2')&(opening.pilot_split=='clean_reference')].set_index('arm').reindex(arms)
fig,axes = plt.subplots(1,3,figsize=(12,4),constrained_layout=True)
for ax,metric,title,unit,factor in [
    (axes[0],'first_open_delay_seconds','First opening minus demo opening','Milliseconds',1000),
    (axes[1],'opening_3d_vs_demo_release_mm','Position error at forecast opening','URDF gripper-frame mm',1),
    (axes[2],'opening_height_vs_demo_release_mm','Height minus demo release height','Signed URDF mm',1)]:
    values = opening[metric]*factor
    ax.bar(arms,values,color=palette)
    for x,value in enumerate(values):
        ax.text(x,value,f'{value:.2f}',ha='center',va='bottom' if value>=0 else 'top')
    ax.set_title(title);ax.set_ylabel(unit);ax.grid(axis='y',alpha=.2);ax.axhline(0,color='black',lw=.6)
    ax.margins(y=.2)
fig.suptitle('Existing Clean Task2: refreshed input5 frames before GT opening\nAll100 selected block forecasts per model contain opening within50 commands; commands only, no rollout')
fig.savefig(out/'release_timing.png',dpi=160);fig.savefig(out/'release_timing.pdf');plt.close(fig)
findings['full50_opening_audit'] = dict(
    existing_Clean_Task2=opening.reset_index().to_dict('records'),
    interpretation='Within all50 commands, every Clean Task2 forecast eventually crosses35. The additional-trained arms predict later opening and a lower opening position. Short-window missing-opening counts must not be called permanent release failures.',
    inputs='Same refreshed recorded observations and paired noise; GT timestamp chosen diagnostically, not available online.')
findings['next_step'] = 'A targeted next candidate is the same865-based OFF recipe with only predeclared release-window loss weighting changed. Reuse the matched OFF control when all batches/schedule/precision remain identical. This tests a hypothesis, not a demonstrated cause or guaranteed improvement. Preserve both Placement and compatible Clean endpoints; do not silently mix contradictory old/new hover targets.'
(out/'findings.json').write_text(json.dumps(findings,indent=2)+'\n')
(out/'finalize_source.py').write_bytes(Path(__file__).read_bytes())
print(main.round(4).to_string(index=False))
print('Independent verification passed.')
