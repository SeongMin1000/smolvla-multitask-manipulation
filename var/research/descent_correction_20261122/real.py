"""Compare two frozen SO101 policies before release, on the same recorded inputs."""
import argparse
import json
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

out = Path(__file__).resolve().parent
previous = out.parent/'575_task1_center_bias_100ep_20261117'
sys.path.insert(0,str(Path.cwd()/'project/scripts/tools'))
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from analyze_smolvla_descent_slot_direction import URDFFK
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors

m = json.loads((previous/'manifest.json').read_text())
parser = argparse.ArgumentParser()
parser.add_argument('--added',action='store_true')
parser.add_argument('--release-check',action='store_true')
parser.add_argument('--switch-prompt',action='store_true')
args = parser.parse_args()
if args.switch_prompt and not args.release_check:
    parser.error('--switch-prompt requires --release-check')
added = args.added
src = (Path.home()/'.cache/huggingface/lerobot/eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged') if added else Path(m['data_root'])
single = next((Path.home()/'.cache/huggingface/hub/models--eslab1234--smolvla_task1_5blocks_v3_330ep_fullft_b16_150k_v1/snapshots').glob('*/model.safetensors')).parent
torch.set_num_threads(3)
torch.backends.cuda.matmul.allow_tf32 = False
torch.backends.cudnn.allow_tf32 = False
checkpoints = {'single':single,'joint':Path(m['checkpoint'])}
models = {}
if args.switch_prompt:
    checkpoints={'stack_prompt':checkpoints['joint']}
for label, ck in checkpoints.items():
    model = load_policy_preserving_checkpoint_dtype(ck,'cuda').float().eval()
    models[label] = (model,*make_pre_post_processors(model.config,pretrained_path=str(ck)))
selections = sorted(np.random.default_rng(575).choice(m['chosen_episodes'],30,replace=False).tolist())
if added:
    selections = list(range(120))
raw = ds.dataset(src/'data',format='parquet').to_table(
    columns=['episode_index','frame_index','action','index','observation.state'],
    filter=ds.field('episode_index').isin(selections)).to_pandas()
episodes = {int(ep):df.sort_values('frame_index') for ep,df in raw.groupby('episode_index')}
annotation = pd.read_csv(out.parent/'575_demo_placement_audit_20261122/all_cycles.csv')
if added:
    verified = pd.read_csv(out.parent/'task1_paths_353_vs_120/cycles.csv').query("source=='new'").copy()
    verified['episode'] = verified.ep-625
    annotated=[]
    merged = ds.dataset('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017/data',format='parquet').to_table(
        columns=['episode_index','frame_index','action','observation.state'],
        filter=(ds.field('episode_index')>=625)&(ds.field('episode_index')<745)).to_pandas()
    checkfk=URDFFK(m['geometry']['urdf'])
    for r in verified.itertuples():
        orig=merged[merged.episode_index==r.ep].sort_values('frame_index')
        df=episodes[r.episode]
        for key in ['action','observation.state']:
            assert np.array_equal(np.stack(orig[key]),np.stack(df[key]))
        xyz=checkfk.points(np.stack(df['observation.state']))
        height=np.median(np.lib.stride_tricks.sliding_window_view(np.pad(xyz@np.array(m['geometry']['table_plane_normal'])*1000,2,mode='symmetric'),5),axis=1)
        above=np.flatnonzero(height[r.start:r.event]>=height[r.event]+20)
        annotated.append(dict(episode=r.episode,color=r.color,close=r.start-15,release=r.event,
                              down20=(r.start+above[-1] if len(above) else np.nan)))
    annotation=pd.DataFrame(annotated)
refs = pd.read_csv(previous/'target_references.csv').query("offset==0 and task=='Task2'").set_index('color')
fk = URDFFK(m['geometry']['urdf'])
normal = np.array(m['geometry']['table_plane_normal'])
plane = np.eye(3)-np.outer(normal,normal)
dataset = LeRobotDataset('eslab1234/'+src.name,root=src,return_uint8=True)
colors = ['Red','Yellow','Wood','Green','Blue']
contexts = []
for row in annotation[annotation.episode.isin(selections)].itertuples():
    ep, color = row.episode, row.color
    df = episodes[ep]
    assert np.array_equal(df.frame_index,np.arange(len(df)))
    release = int(row.release)
    ref = fk.points(np.stack(df.action.iloc[[release]]))[0]
    axis = (refs.loc[color,['x_m','y_m','z_m']].to_numpy(float)-ref)@plane
    if np.linalg.norm(axis)<.005:
        continue
    axis /= np.linalg.norm(axis)
    first = int(row.close)+15
    stages = [('postclose',first),('transport_mid',(release+first)//2),('down20',int(row.down20) if pd.notna(row.down20) else release)]
    if args.release_check:
        stages=[('last30',release-29)]
    for stage,frame in stages:
        if frame>=release-8:
            continue
        h = min(30,release-frame+int(args.release_check))
        contexts.append(dict(ep=ep,color=color,stage=stage,frame=frame,release=release,h=h,axis=axis,
                             seed=ep*10000+colors.index(color)*100+['postclose','transport_mid','down20','last30'].index(stage),
                             ref=ref,index=int(df['index'].iloc[frame])))
rows = []
for st in range(0,len(contexts),4):
    chunk = contexts[st:st+4]
    samples = [dataset[c['index']] for c in chunk]
    for s,c in zip(samples,chunk):
        assert int(s['episode_index'])==c['ep'] and int(s['frame_index'])==c['frame']
    noise = torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for c in chunk]).cuda()
    pred = {}
    for label,(model,pre,post) in models.items():
        if args.switch_prompt:
            tasks=pd.read_parquet(Path(m['data_root'])/'meta/tasks.parquet')
            slot,stack=tasks.sort_values('task_index').index.tolist()
            assert all(s['task']==slot for s in samples) and 'stack' in stack.lower()
            for s in samples:s['task']=stack
        batch = prepare_torch_batch(samples,pre,torch.device('cuda'))
        batch.pop('action',None)
        model.reset()
        with torch.inference_mode():
            pred[label]=post(model.predict_action_chunk(batch,noise=noise.clone())).cpu().numpy()
    for i,c in enumerate(chunk):
        df=episodes[c['ep']]
        f,h=c['frame'],c['h']
        axis=c['axis']
        xy = fk.points(np.stack(df.action.iloc[f:f+h]))
        tail = slice(max(0,h-5),h)
        startpos=fk.points(np.stack(df['observation.state'].iloc[[f]]))[0]
        result={k:c[k] for k in ['ep','color','stage','frame','release','h','seed']}
        result['start_rel_release_mm']=float((startpos-c['ref'])@axis*1000)
        target=refs.loc[c['color'],['x_m','y_m','z_m']].to_numpy(float)
        actual=xy[tail].mean(axis=0)
        actual_center=np.linalg.norm((actual-target)@plane)*1000
        result['actual_center_mm']=actual_center
        result['goal_separation_mm']=np.linalg.norm((c['ref']-target)@plane)*1000
        trace_start=max(0,f+h-1-30)
        trace=fk.points(np.stack(df.action.iloc[trace_start:c['release']+1]))
        for label,array in pred.items():
            forecast = fk.points(array[i,:h])
            err = (forecast[tail]-xy[tail]).mean(axis=0)
            result[label]=float(err@axis*1000)
            result[label+'_planar_mm']=float(np.linalg.norm(err@plane)*1000)
            end=forecast[tail].mean(axis=0)
            dc=np.linalg.norm((end-target)@plane)*1000
            dslt=np.linalg.norm((end-c['ref'])@plane)*1000
            result[label+'_closer_center_mm']=actual_center-dc
            result[label+'_closer_stack_than_slot']=bool(dc<dslt)
            # Give a pure phase lag the best possible match anywhere on the last second of the expert path.
            best=np.argmin(np.linalg.norm((end-trace)@plane,axis=1))
            result[label+'_nearest_path_mm']=np.linalg.norm((end-trace[best])@plane)*1000
            result[label+'_resid_inward_mm']=(end-trace[best])@axis*1000
        if not args.switch_prompt:
            result['difference']=result['joint']-result['single']
        rows.append(result)
    if st%100==0:print(st,len(contexts),flush=True)
pd.DataFrame(rows).to_csv(out/(('added' if added else 'real')+('_prompt.csv' if args.switch_prompt else ('_release.csv' if args.release_check else '_transport.csv'))),index=False)
