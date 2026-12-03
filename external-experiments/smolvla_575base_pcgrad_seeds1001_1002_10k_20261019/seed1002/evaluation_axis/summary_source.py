#!/usr/bin/env python3
"""Separate arm/gripper FM losses and rescore saved FK forecasts by descent phase."""

import argparse
import collections
import json
from pathlib import Path
import shutil

import numpy as np
import pandas as pd

from evaluate_smolvla_575_axis_losses import PAIR, PRIOR, ROOT, JOINTS
from analyze_smolvla_descent_slot_direction import URDFFK

DEFAULT_PAIR = PAIR

PHASES = ['early', 'middle', 'late']
LOSS_METRICS = ['all6', 'arm5'] + JOINTS
FK_METRICS = ['positive_slot_mm', 'signed_slot_mm', 'planar_rmse_mm',
              'peak_positive_slot_mm', 'pan_mae_deg', 'arm_rmse_deg', 'gripper_mae_raw']
KEYS = ['model', 'source', 'task', 'protocol', 'phase', 'episode', 'color']


def phase_masks(start, release, frames):
    """Disjoint thirds on absolute command frames, plus an overlapping15-frame tail."""
    frames = np.asarray(frames)
    assert release >= start and np.all((frames >= start) & (frames <= release))
    bins = np.minimum(2, 3*(frames-start)//(release-start+1))
    masks = {'full_descent': np.ones(len(frames), dtype=bool)}
    masks.update({phase:bins == i for i,phase in enumerate(PHASES)})
    masks['opening15_refresh'] = frames >= max(start, release-14)
    assert np.array_equal(sum(masks[p].astype(int) for p in PHASES), np.ones(len(frames)))
    return masks


def metadata_map(groups):
    meta = {}
    for group in groups.values():
        for c in group:
            if c['dataset'] != 'original':
                continue
            ep = c['episode']+(625 if c['source'] == 'Task1_branch' else 0)
            key = (c['source'], ep, c['color'], c['protocol'], c['frame'])
            value = (c['start_frame'], c['release_frame'])
            if key in meta:
                assert meta[key] == value
            meta[key] = value
    return meta


def loss_windows(c, meta):
    if c['protocol'] == 'uniform_episode':
        return {'all50':np.ones(50, dtype=bool)}
    masks = {'all50_from_anchor':np.ones(50, dtype=bool)}
    focus = np.zeros(50, dtype=bool); focus[c['focus_start']:c['focus_end']] = True
    if c['protocol'] == 'release_chunk':
        masks['opening15_single_chunk'] = focus
    else:
        masks['unscored_future_from_anchor'] = ~focus
        start, release = meta[(c['source'],c['episode'],c['color'],c['protocol'],c['frame'])]
        indices = np.flatnonzero(focus)
        for phase, selected in phase_masks(start,release,c['frame']+indices).items():
            mask = np.zeros(50,dtype=bool); mask[indices] = selected
            masks[phase] = mask
    return masks


def summarize_axes(out, contexts, groups):
    meta = metadata_map(groups); records = []; scalar_errors = []
    for path in sorted(out.glob('*_losses.npz')):
        label = path.name.removesuffix('_losses.npz')
        data = np.load(path); losses,valid = data['losses'],data['valid']
        assert losses.shape == (len(contexts),4,50,6) and valid.shape == (len(contexts),50)
        if 'scalar_full' in data:
            # Independently reduce the saved raw tensor, including episode masks.
            totals = (losses.astype(np.float64)*valid[:,None,:,None]).sum(axis=(2,3))
            reconstructed = totals/(valid.sum(axis=1)[:,None]*6)
            scalar_errors.append(float(np.max(np.abs(reconstructed-data['scalar_full']))))
            assert np.allclose(reconstructed,data['scalar_full'],rtol=2e-7,atol=2e-7), scalar_errors[-1]
        average = losses.mean(axis=1,dtype=np.float64)
        sums = collections.defaultdict(lambda: [np.zeros(6),0])
        for i,c in enumerate(contexts):
            for phase,mask in loss_windows(c,meta).items():
                selected = mask & valid[i]
                if not selected.any():
                    continue
                key = (label,c['source'],c['task'],c['protocol'],phase,c['episode'],c['color'])
                sums[key][0] += average[i,selected].sum(axis=0)
                sums[key][1] += int(selected.sum())
        for key,(total,count) in sums.items():
            values = total/count
            row = dict(zip(KEYS,key), frame_count=count,all6=float(values.mean()),arm5=float(values[:5].mean()),
                       **dict(zip(JOINTS,values.tolist())))
            assert abs(row['all6']-(5*row['arm5']+row['gripper'])/6) < 1e-12
            records.append(row)
    episodes = pd.DataFrame(records)
    episodes.to_csv(out/'axis_episode_scores.csv',index=False)
    colors = episodes.groupby(KEYS[:5]+['color'],as_index=False)[LOSS_METRICS].mean()
    colors.to_csv(out/'axis_color_scores.csv',index=False)
    macro = colors.groupby(KEYS[:5],as_index=False)[LOSS_METRICS].mean()
    macro.to_csv(out/'axis_macro.csv',index=False)
    prior = pd.read_csv(PRIOR/'loss_summary.csv') if PAIR.resolve()==DEFAULT_PAIR.resolve() else None
    checks = []
    for row in macro.itertuples():
        if prior is None:
            continue
        metric = 'fm_loss' if row.phase in ['all50','all50_from_anchor'] else 'focused_fm_loss'
        if row.phase not in ['all50','all50_from_anchor','full_descent','opening15_single_chunk']:
            continue
        expected = prior[(prior.model == row.model) & (prior.source == row.source) &
                         (prior.task == row.task) & (prior.protocol == row.protocol)]
        assert len(expected) == 1
        checks.append(abs(row.all6-float(expected.iloc[0][metric])))
    assert not checks or max(checks) < 2e-7, checks
    return episodes, macro, dict(previous_aggregate_checks=len(checks),max_abs=max(checks,default=None),
                                 own_scalar_reductions=len(scalar_errors),own_scalar_max_abs=max(scalar_errors,default=None))


def paired_scores(episodes, metrics):
    pairs = [('OFF_005000','GLOBAL_005000'),('OFF_010000','GLOBAL_010000'),
             ('OFF_005000','OFF_010000'),('GLOBAL_005000','GLOBAL_010000')]
    result = []
    for left,right in pairs:
        joined = episodes[episodes.model == left].merge(episodes[episodes.model == right],
            on=KEYS[1:],suffixes=('_left','_right'),validate='one_to_one')
        for key,group in joined.groupby(KEYS[1:5]):
            for metric in metrics:
                current = group.assign(delta=group[metric+'_right']-group[metric+'_left'])
                if current.delta.isna().all():
                    continue
                assert current.delta.notna().all()
                blocks = [current.groupby('episode').delta.mean().to_numpy()] if key[0] == 'clean' else [
                    g.delta.to_numpy() for _,g in current.groupby('color')]
                rng = np.random.default_rng(20261019)
                boot = np.mean([v[rng.integers(len(v),size=(5000,len(v)))].mean(1) for v in blocks],axis=0)
                ref = float(group.groupby('color')[metric+'_left'].mean().mean())
                alt = float(group.groupby('color')[metric+'_right'].mean().mean())
                result.append(dict(left=left,right=right,**dict(zip(KEYS[1:5],key)),metric=metric,
                    reference=ref,alternative=alt,delta=alt-ref,
                    relative_reduction_percent=100*(ref-alt)/ref if ref else np.nan,
                    ci_low=float(np.quantile(boot,.025)),ci_high=float(np.quantile(boot,.975)),
                    physical_episodes=group.episode.nunique()))
    return pd.DataFrame(result)


def rescore_fk(out, groups):
    manifest = json.loads((PAIR/'experiment_manifest.json').read_text())
    wanted = set(manifest['excluded_episodes']); tables = []
    for path in sorted(Path(manifest['data_root']).glob('data/**/*.parquet')):
        frame = pd.read_parquet(path,columns=['episode_index','frame_index','action'])
        frame = frame[frame.episode_index.isin(wanted)]
        if len(frame):
            tables.append(frame)
    data = pd.concat(tables,ignore_index=True)
    truth = {int(ep):np.stack(v.sort_values('frame_index').action) for ep,v in data.groupby('episode_index')}
    geometry = ROOT/'outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation'
    g = json.loads((geometry/'validation.json').read_text()); fk = URDFFK(g['urdf'])
    normal = np.array(g['table_plane_normal']); plane = np.eye(3)-np.outer(normal,normal)
    slot_data = pd.read_csv(geometry/'task1_slot_references.csv')
    slots = {(r.source,r.color):np.array([r.x_m,r.y_m,r.z_m]) for r in slot_data.itertuples() if r.tcp_local_z_offset_m == 0}
    rows = []
    for label in ['OFF_005000','OFF_010000','GLOBAL_005000','GLOBAL_010000']:
        forecasts = np.load(PAIR/'evaluation'/(label+'_actions.npz'))
        buckets = collections.defaultdict(list)
        for name,contexts in groups.items():
            for c,pred in zip(contexts,forecasts[name],strict=True):
                if c['dataset'] != 'original':
                    continue
                ep = c['episode']+(625 if c['source'] == 'Task1_branch' else 0)
                a = truth[ep]
                if c['protocol'] == 'full_descent_refresh':
                    indices = np.arange(c['horizon'])
                    masks = phase_masks(c['start_frame'],c['release_frame'],c['frame']+indices)
                else:
                    offset = c['release_frame']-c['frame']
                    indices = np.arange(max(0,offset-14),offset+1)
                    masks = {'opening15_single_chunk':np.ones(len(indices),dtype=bool)}
                frames = c['frame']+indices
                # Preserve squared-RMSE partition identities in the CPU audit.
                difference = pred[indices].astype(np.float64)-a[frames].astype(np.float64)
                errors = (fk.points(pred[indices])-fk.points(a[frames]))@plane*1000
                if c['task'] == 'Task2':
                    axis = plane@(slots[('clean' if c['source']=='clean' else 'branch',c['color'])]-fk.points(a[c['release_frame']]))
                    assert np.linalg.norm(axis) > .005
                    along = errors@(axis/np.linalg.norm(axis))
                else:
                    along = np.full(len(indices),np.nan)
                for phase,mask in masks.items():
                    if not mask.any():
                        continue
                    key = (label,c['source'],c['task'],c['protocol'],phase,ep,c['color'],c['noise_draw'])
                    buckets[key].append((frames[mask],errors[mask],along[mask],difference[mask],c))
        for key,entries in buckets.items():
            entries.sort(key=lambda v:v[0][0])
            frames = np.concatenate([v[0] for v in entries]); errors = np.concatenate([v[1] for v in entries])
            along = np.concatenate([v[2] for v in entries]); difference = np.concatenate([v[3] for v in entries])
            assert len(np.unique(frames)) == len(frames) and np.all(np.diff(frames)==1)
            if key[4] == 'full_descent':
                c = entries[0][4]
                assert np.array_equal(frames,np.arange(c['start_frame'],c['release_frame']+1))
            row = dict(zip(KEYS+['noise_draw'],key),frame_count=len(frames),
                positive_slot_mm=float(np.maximum(along,0).mean()),signed_slot_mm=float(along.mean()),
                planar_rmse_mm=float(np.sqrt(np.square(errors).sum(1).mean())),
                peak_positive_slot_mm=float(np.maximum(along,0).max()),
                pan_mae_deg=float(np.abs(difference[:,0]).mean()),
                arm_rmse_deg=float(np.sqrt(np.square(difference[:,:5]).mean())),
                gripper_mae_raw=float(np.abs(difference[:,5]).mean()))
            rows.append(row)
    raw = pd.DataFrame(rows); raw.to_csv(out/'fk_episode_noise.csv',index=False)
    episodes = raw.groupby(KEYS,as_index=False)[FK_METRICS+['frame_count']].mean()
    episodes.to_csv(out/'fk_episode_scores.csv',index=False)
    colors = episodes.groupby(KEYS[:5]+['color'],as_index=False)[FK_METRICS].mean()
    colors.to_csv(out/'fk_color_scores.csv',index=False)
    macro = colors.groupby(KEYS[:5],as_index=False)[FK_METRICS].mean()
    macro.to_csv(out/'fk_macro.csv',index=False)
    previous = pd.read_csv(PAIR/'evaluation/episode_scores.csv')
    # Map Task1-local IDs in old FK files back into the shared original865 space.
    previous.loc[previous.source == 'Task1_branch','episode'] += 625
    keep = episodes[episodes.phase.isin(['full_descent','opening15_single_chunk'])]
    merged = keep.merge(previous,on=['model','source','task','protocol','episode','color'],
                        suffixes=('_new','_old'),validate='one_to_one')
    assert len(merged) == len(keep)
    differences = {m:float((merged[m+'_new']-merged[m+'_old']).abs().max())
                   for m in ['positive_slot_mm','signed_slot_mm','planar_rmse_mm','peak_positive_slot_mm']}
    assert max(differences.values()) < 1e-9, differences
    return episodes, macro, dict(previous_fk_episode_checks=len(merged),max_abs=differences)


def contributions(macro):
    rows = []
    for step in [5000,10000]:
        joined = macro[macro.model == f'OFF_{step:06d}'].merge(macro[macro.model == f'GLOBAL_{step:06d}'],
            on=KEYS[1:5],suffixes=('_off','_on'),validate='one_to_one')
        for r in joined.to_dict('records'):
            arm = 5/6*(r['arm5_off']-r['arm5_on'])
            grip = 1/6*(r['gripper_off']-r['gripper_on'])
            total = r['all6_off']-r['all6_on']
            assert abs(total-arm-grip) < 1e-12
            rows.append(dict(step=step,**{k:r[k] for k in KEYS[1:5]},total_gain=total,
                arm_contribution=arm,gripper_contribution=grip,
                arm_share_percent=100*arm/total if abs(total)>1e-12 else np.nan,
                gripper_share_percent=100*grip/total if abs(total)>1e-12 else np.nan))
    return pd.DataFrame(rows)


def verify_phase_partition(episode, metrics, squared=()):
    checks = 0; largest = 0.
    for _,group in episode[episode.protocol=='full_descent_refresh'].groupby(
            ['model','source','task','episode','color']):
        original = group[group.phase=='full_descent'].iloc[0]
        thirds = group[group.phase.isin(PHASES)]
        assert len(thirds) == 3 and int(thirds.frame_count.sum()) == int(original.frame_count)
        for metric in metrics:
            values = thirds[metric].to_numpy()
            if np.isnan(values).all():
                continue
            assert np.isfinite(values).all()
            reconstructed = np.average(values**2 if metric in squared else values,weights=thirds.frame_count)
            expected = original[metric]**2 if metric in squared else original[metric]
            largest = max(largest,abs(reconstructed-expected)); checks += 1
    assert largest < 1e-9, largest
    return dict(checks=checks,max_abs=largest)


def align_color_changes(out):
    loss = pd.read_csv(out/'axis_color_scores.csv')
    fk = pd.read_csv(out/'fk_color_scores.csv')
    records = []
    keys = ['source','task','protocol','phase','color']
    for step in [5000,10000]:
        left,right = f'OFF_{step:06d}',f'GLOBAL_{step:06d}'
        a = loss[loss.model==left].merge(loss[loss.model==right],on=keys,suffixes=('_off','_on'))
        b = fk[fk.model==left].merge(fk[fk.model==right],on=keys,suffixes=('_off','_on'))
        joined = a.merge(b,on=keys,validate='one_to_one')
        for r in joined.to_dict('records'):
            records.append(dict(step=step,**{k:r[k] for k in keys},
                arm_gain_percent=100*(r['arm5_off']-r['arm5_on'])/r['arm5_off'],
                gripper_gain_percent=100*(r['gripper_off']-r['gripper_on'])/r['gripper_off'],
                slotward_gain_mm=r['positive_slot_mm_off']-r['positive_slot_mm_on'],
                planar_gain_mm=r['planar_rmse_mm_off']-r['planar_rmse_mm_on']))
    result = pd.DataFrame(records); result.to_csv(out/'color_phase_alignment.csv',index=False)
    return result


def plot(out, loss, fk):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,axes = plt.subplots(2,3,figsize=(16,8),constrained_layout=True)
    names = ['arm5','gripper']+JOINTS[:5]
    for ax,source,task,title in [(axes[0,0],'Task1_branch','Task1','Task1 whole-episode joint losses'),
                                (axes[0,1],'Original865_Task2','Task2','Task2 whole-episode joint losses')]:
        part = loss[(loss.source==source)&(loss.task==task)&(loss.phase=='all50')].set_index('model')
        for step,offset,color in [(5000,-.18,'#9ab9ce'),(10000,.18,'#e69555')]:
            off = part.loc[f'OFF_{step:06d}',names].to_numpy(dtype=float)
            on = part.loc[f'GLOBAL_{step:06d}',names].to_numpy(dtype=float)
            ax.bar(np.arange(len(names))+offset,100*(off-on)/off,width=.36,label=f'{step//1000}k',color=color)
        ax.axhline(0,color='black',lw=.8);ax.set_xticks(range(len(names)),['Arm5','Grip','Pan','Lift','Elbow','Flex','Roll'],rotation=25)
        ax.set_ylabel('ON reduction vs OFF (%)');ax.set_title(title,fontsize=10);ax.legend()
    specs = [(axes[0,2],loss,'arm5','Descent arm5 FM loss','Normalized FM MSE'),
             (axes[1,0],loss,'gripper','Descent gripper FM loss','Normalized FM MSE'),
             (axes[1,1],fk,'positive_slot_mm','Descent positive slotward error','mm'),
             (axes[1,2],fk,'planar_rmse_mm','Descent total planar error','mm')]
    for ax,frame,metric,title,ylabel in specs:
        part = frame[(frame.source=='Original865_Task2')&(frame.task=='Task2')&(frame.protocol=='full_descent_refresh')]
        for arm,color in [('OFF','#2878b5'),('GLOBAL','#d76b24')]:
            for step,style in [(5000,'--'),(10000,'-')]:
                values = part[part.model==f'{arm}_{step:06d}'].set_index('phase').reindex(PHASES)[metric]
                ax.plot(range(3),values,'o'+style,color=color,label=f'{"ON" if arm=="GLOBAL" else "OFF"} {step//1000}k')
        ax.set_xticks(range(3),['Early','Middle','Late']);ax.set_title(title,fontsize=10)
        ax.set_ylabel(ylabel);ax.grid(alpha=.2);ax.legend(fontsize=8)
    fig.suptitle('Fixed575 comparison: arm/gripper and data-defined descent thirds\n'
        'FM: four fixed noise/time draws. FK: saved predicted commands on recorded scenes; no physical success measurement.',fontsize=11)
    fig.savefig(out/'axis_phase_comparison.png',dpi=170);fig.savefig(out/'axis_phase_comparison.pdf');plt.close(fig)
    aligned = pd.read_csv(out/'color_phase_alignment.csv')
    aligned = aligned[(aligned.step==10000)&(aligned.source=='Original865_Task2')&
                      (aligned.protocol=='full_descent_refresh')&aligned.phase.isin(PHASES)]
    colors = ['Red','Yellow','Wood','Green','Blue']
    fig,axes = plt.subplots(1,3,figsize=(12,5),constrained_layout=True)
    for ax,metric,title in zip(axes,['arm_gain_percent','slotward_gain_mm','planar_gain_mm'],
        ['Arm5 FM gain (%)','Slotward error gain (mm)','Planar error gain (mm)'],strict=True):
        grid = aligned.pivot(index='color',columns='phase',values=metric).reindex(index=colors,columns=PHASES).to_numpy()
        limit = max(float(np.abs(grid).max()),1e-8)
        im = ax.imshow(grid,cmap='RdBu',vmin=-limit,vmax=limit,aspect='auto')
        ax.set_xticks(range(3),['Early','Middle','Late']);ax.set_yticks(range(5),colors);ax.set_title(title,fontsize=10)
        for i in range(5):
            for j in range(3):
                ax.text(j,i,f'{grid[i,j]:+.2f}',ha='center',va='center',fontsize=9,
                        color='white' if abs(grid[i,j])>.6*limit else 'black')
        fig.colorbar(im,ax=ax,shrink=.8)
    fig.suptitle('10k ON vs OFF by color and descent third\nPositive = ON closer to reference; descriptive means, no physical success claim.',fontsize=11)
    fig.savefig(out/'color_phase_alignment.png',dpi=170);fig.savefig(out/'color_phase_alignment.pdf');plt.close(fig)


def self_test():
    frames = np.arange(9)+100; masks = phase_masks(100,108,frames)
    for i,p in enumerate(PHASES):
        assert np.array_equal(frames[masks[p]],np.arange(100+i*3,103+i*3))
    m = phase_masks(100,129,np.arange(100,130))
    assert np.array_equal(np.arange(100,130)[m['opening15_refresh']],np.arange(115,130))
    # A short chunk straddles the boundary: split actions, never classify the entire anchor.
    m = phase_masks(0,29,np.arange(8,13))
    assert m['early'].tolist()==[True,True,False,False,False]
    assert m['middle'].tolist()==[False,False,True,True,True]
    values = np.array([1.,2.,3.,4.,5.,60.])
    assert values.mean()==(5*values[:5].mean()+values[5])/6
    print('PASS: disjoint thirds, inclusive opening15, chunk boundary splitting and arm/gripper reconstruction')


def write_conclusion(out):
    changes = pd.read_csv(out/'paired_axis_changes.csv')
    def item(left,right,source,phase,metric,protocol='full_descent_refresh'):
        row = changes[(changes.left==left)&(changes.right==right)&(changes.source==source)&
                      (changes.protocol==protocol)&(changes.phase==phase)&(changes.metric==metric)]
        assert len(row)==1
        return row.iloc[0].to_dict()
    whole = {source:{metric:item('OFF_010000','GLOBAL_010000',source,'all50',metric,'uniform_episode')
                     for metric in ['arm5','gripper']}
             for source in ['Task1_branch','Original865_Task2']}
    progress = {phase:{metric:item('GLOBAL_005000','GLOBAL_010000','Original865_Task2',phase,metric)
                       for metric in ['all6','arm5','gripper']}
                for phase in ['full_descent','late','opening15_refresh']}
    aligned = pd.read_csv(out/'color_phase_alignment.csv')
    counts = {}
    for step in [5000,10000]:
        sub = aligned[(aligned.step==step)&(aligned.source=='Original865_Task2')&
                      (aligned.protocol=='full_descent_refresh')&aligned.phase.isin(PHASES)]
        counts[str(step)] = dict(color_phase_cells=len(sub),
            both_arm_fm_and_slot_error_lower=int(((sub.arm_gain_percent>0)&(sub.slotward_gain_mm>0)).sum()))
    result = dict(
        whole_episode_10k=whole, on_training_5k_to_10k=progress,
        descent_10k_arm_comparison=item('OFF_010000','GLOBAL_010000','Original865_Task2','full_descent','arm5'),
        color_phase_descriptive_counts=counts,
        findings=[
            'Whole-episode ON10k arm5 loss is lower than OFF10k for both tasks; the benefit is not solely gripper loss.',
            'Within ON5k->10k, descent all6 FM loss decreases while arm5 FM loss increases; the aggregate improvement is driven by gripper error reduction.',
            'Late-descent and refreshed opening15 arm losses also increase within ON5k->10k.',
            'At10k, mean descent-prefix arm loss is higher with ON, with an exploratory interval including zero; mean slotward FK error is higher in every temporal third.',
            'Some5k color/phase means jointly improve, but no10k color/phase cell has both lower arm FM and lower slotward error. These are descriptive reused-data checks, not independent discovery tests.',
            'Single release-reaching chunks can have lower arm loss with ON, while refreshed short-prefix results differ. Do not collapse these observation/horizon protocols into one metric.'
        ],
        interpretation='This localizes which axis/time/horizon averages produce the measured loss trends. It does not identify a unique training-gradient cause or explain cm-scale physical failures.',
        additional_training_started=False,
        decision='Retain the preliminary whole-episode optimization finding; current evidence does not support PCGrad as a remedy for Task2 descent slotward bias.',
        limitations='One training seed; four evaluation FM draws are not four training runs. Existing selected episodes and normalization statistics were reused. No physical rollout, motor tracking or contact/block-success measurement.')
    (out/'conclusion.json').write_text(json.dumps(result,indent=2)+'\n')


def main():
    global PAIR
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--output-dir',type=Path)
    p.add_argument('--experiment',type=Path,default=DEFAULT_PAIR)
    p.add_argument('--self-test',action='store_true')
    args = p.parse_args()
    if args.self_test:
        self_test();return
    if args.output_dir is None:
        p.error('--output-dir required')
    PAIR = args.experiment
    out = args.output_dir
    assert (out/'COMPLETE').exists()
    plan = json.loads((out/'plan.json').read_text())
    groups = json.loads((PAIR/'evaluation/fixed_evaluation_plan.json').read_text())['groups']
    loss_ep,loss_macro,loss_checks = summarize_axes(out,plan['contexts'],groups)
    fk_ep,fk_macro,fk_checks = rescore_fk(out,groups)
    paired_scores(loss_ep,LOSS_METRICS).to_csv(out/'paired_axis_changes.csv',index=False)
    paired_scores(fk_ep,FK_METRICS).to_csv(out/'paired_fk_changes.csv',index=False)
    contributions(loss_macro).to_csv(out/'gain_contributions.csv',index=False)
    # Phase-aligned paired means, retaining different FM/generation noise protocols.
    aligned = loss_ep.merge(fk_ep,on=KEYS,suffixes=('_fm','_fk'),how='inner',validate='one_to_one')
    assert np.array_equal(aligned.frame_count_fm,aligned.frame_count_fk)
    aligned.to_csv(out/'phase_aligned_episode_scores.csv',index=False)
    align_color_changes(out)
    loss_partition = verify_phase_partition(loss_ep,LOSS_METRICS)
    fk_partition = verify_phase_partition(fk_ep,['positive_slot_mm','signed_slot_mm','planar_rmse_mm','arm_rmse_deg'],
                                          squared=['planar_rmse_mm','arm_rmse_deg'])
    plot(out,loss_macro,fk_macro)
    (out/'independent_summary_checks.json').write_text(json.dumps(dict(loss=loss_checks,fk=fk_checks,
        loss_phase_reconstruction=loss_partition,fk_phase_reconstruction=fk_partition,
        fm_fk_phase_frame_counts_identical=True,
        scope='Loss axis decomposition is exact; FK from previously saved forecasts. Phase alignment is not causal attribution.',
        limitations='One training seed, reused diagnostic episodes/statistics, exploratory intervals without multiple-comparison correction; no physical rollout.'),indent=2)+'\n')
    shutil.copy2(__file__,out/'summary_source.py')
    if PAIR.resolve()==DEFAULT_PAIR.resolve():
        write_conclusion(out)
    else:
        (out/'conclusion.json').write_text(json.dumps(dict(
            training_seed=json.loads((PAIR/'experiment_manifest.json').read_text())['seed'],
            status='Per-seed evaluation complete; interpretation deferred to the prelocked three-seed aggregate.',
            additional_training_beyond_10k=False,physical_rollout=False),indent=2)+'\n')
    (out/'ANALYSIS_COMPLETE').write_text('Axis decomposition and phase-aligned saved-forecast rescoring completed. No new training.\n')
    print(loss_macro[(loss_macro.source.isin(['Task1_branch','Original865_Task2'])) &
        (loss_macro.phase.isin(['all50']+PHASES))][KEYS[:5]+['all6','arm5','gripper']].to_string(index=False))
    print(fk_macro[(fk_macro.source=='Original865_Task2')&fk_macro.phase.isin(PHASES)][KEYS[:5]+['positive_slot_mm','planar_rmse_mm']].to_string(index=False))


if __name__ == '__main__':
    main()
