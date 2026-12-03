"""Input-source factorial on physically similar release-phase observations."""
from pathlib import Path
from itertools import product,permutations
import argparse
import json,sys
import numpy as np
import pandas as pd
import pyarrow.dataset as ds
import torch

out=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()/'project/scripts/tools'))
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from analyze_smolvla_descent_slot_direction import URDFFK
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.policies.factory import make_pre_post_processors
from lerobot.datasets.lerobot_dataset import LeRobotDataset

old=out.parent/'575_task1_center_bias_100ep_20261117'
m=json.loads((old/'manifest.json').read_text())
fk=URDFFK(m['geometry']['urdf'])
normal=np.array(m['geometry']['table_plane_normal'])
plane=np.eye(3)-np.outer(normal,normal)
refs=pd.read_csv(old/'target_references.csv').query('offset==0').set_index(['task','color'])
paths=[Path(m['data_root']),Path.home()/'.cache/huggingface/lerobot/eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged']
datasets=[LeRobotDataset('eslab1234/'+p.name,root=p,return_uint8=True) for p in paths]
windows=[]
for n,p in zip(['real','added'],paths):
    selected=pd.read_csv(out/f'{n}_release.csv')[['ep','color','frame']]
    raw=ds.dataset(p/'data',format='parquet').to_table(columns=['episode_index','frame_index','index','observation.state'],filter=ds.field('episode_index').isin(selected.ep.unique())).to_pandas().rename(columns={'episode_index':'ep','frame_index':'frame'})
    windows.append(selected.merge(raw,on=['ep','frame'],validate='one_to_one'))
torch.set_num_threads(2)
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
single=next((Path.home()/'.cache/huggingface/hub/models--eslab1234--smolvla_task1_5blocks_v3_330ep_fullft_b16_150k_v1/snapshots').glob('*/model.safetensors')).parent
models=[]
for ck in [single,Path(m['checkpoint'])]:
    model=load_policy_preserving_checkpoint_dtype(ck,'cuda').float().eval()
    models.append((model,*make_pre_post_processors(model.config,pretrained_path=str(ck))))
keys=['observation.images.top','observation.images.wrist','observation.state']
masks=list(product([0,1],repeat=3))
parser=argparse.ArgumentParser()
parser.add_argument('--tone-check',action='store_true')
parser.add_argument('--wrist-by-model',action='store_true')
args=parser.parse_args()
tone=args.tone_check
if tone and args.wrist_by_model:
    parser.error('Choose one analysis per run')
def match_tone(src, ref):
    x,y=src.numpy(),ref.numpy()
    assert x.dtype==y.dtype==np.uint8
    mapped=np.empty_like(x)
    for channel in range(3):
        a=np.bincount(x[channel].ravel(),minlength=256).cumsum()
        b=np.bincount(y[channel].ravel(),minlength=256).cumsum()
        assert a[-1]==b[-1]
        table=np.searchsorted(b,a).clip(0,255).astype(np.uint8)
        mapped[channel]=table[x[channel]]
    return torch.from_numpy(mapped)
all_rows=[]
for ci,color in enumerate(['Red','Yellow','Wood','Green','Blue']):
    a,b=[w[w.color==color].reset_index(drop=True) for w in windows]
    sa,sb=[np.stack(t['observation.state']) for t in [a,b]]
    gap=np.linalg.norm(fk.points(sa)[:,None]-fk.points(sb)[None,:],axis=2)*1000
    q=np.sqrt(np.mean((sa[:,None,:5]-sb[None,:,:5])**2,axis=2))
    jaw=np.abs(sa[:,None,5]-sb[None,:,5]);cost=gap/15+q/6+jaw/5
    used_a=set();used_b=set()
    reference=lambda task:refs.loc[task,color][['x_m','y_m','z_m']].to_numpy(float)
    axis=(reference('Task2')-reference('Task1'))@plane
    axis/=np.linalg.norm(axis)
    for idx in np.argsort(cost,axis=None):
        i,j=np.unravel_index(idx,cost.shape)
        if i in used_a or j in used_b or gap[i,j]>20 or q[i,j]>6 or jaw[i,j]>5: continue
        used_a.add(i);used_b.add(j)
        pair=[d[int(r.iloc[k]['index'])] for d,r,k in zip(datasets,[a,b],[i,j])]
        assert pair[0]['task']==pair[1]['task']
        samples=[dict(pair[0],**{key:pair[v][key] for key,v in zip(keys,mask)}) for mask in masks]
        if tone:
            old_wrist,new_wrist=pair[0][keys[1]],pair[1][keys[1]]
            old_tone_new=match_tone(old_wrist,new_wrist)
            new_tone_old=match_tone(new_wrist,old_wrist)
            samples=[dict(pair[other],**{keys[1]:wrist}) for other in [0,1] for wrist in [old_wrist,new_wrist,new_tone_old,old_tone_new]]
        scores=[]
        seed=100*ci+len(used_a)+221122
        noise=torch.randn(50,32,generator=torch.Generator().manual_seed(seed))[None].repeat(4,1,1).cuda()
        for model,pre,post in models:
            xyz=[]
            for batch_start in [0,4]:
                batch=prepare_torch_batch(samples[batch_start:batch_start+4],pre,torch.device('cuda'))
                batch.pop('action',None);model.reset()
                with torch.inference_mode():
                    pred=post(model.predict_action_chunk(batch,noise=noise.clone())).cpu().numpy()
                xyz.extend((fk.points(cmd[25:30]).mean(axis=0)@axis*1000 for cmd in pred))
            scores.append(np.array(xyz))
        if tone:
            result=(scores[1]-scores[0]).reshape(2,4).mean(axis=0)
            all_rows.append(dict(color=color,old_ep=int(a.iloc[i].ep),new_ep=int(b.iloc[j].ep),
                wrist_change=result[1]-result[0],remaining_after_tone_match=result[2]-result[0],
                old_geometry_tone_only=result[3]-result[0]))
            if len(used_a)==8: break
            continue
        if args.wrist_by_model:
            row=dict(color=color,old_ep=int(a.iloc[i].ep),new_ep=int(b.iloc[j].ep))
            for model_name,raw_scores in zip(['single330','joint575'],scores):
                by_input=dict(zip(masks,raw_scores))
                delta={(t,s):by_input[t,1,s]-by_input[t,0,s] for t,s in product([0,1],repeat=2)}
                row[model_name+'_original_top_state_mm']=delta[0,0]
                row[model_name+'_later_top_state_mm']=delta[1,1]
                row[model_name+'_wrist_shapley_mm']=(2*delta[0,0]+delta[1,0]+delta[0,1]+2*delta[1,1])/6
            all_rows.append(row)
            if len(used_a)==8: break
            continue
        effects=dict(zip(masks,scores[1]-scores[0]))
        allocation=np.zeros(3)
        for order in permutations(range(3)):
            mask=[0,0,0]
            for k in order:
                value=effects[tuple(mask)];mask[k]=1
                allocation[k]+=(effects[tuple(mask)]-value)/6
        total=effects[(1,1,1)]-effects[(0,0,0)]
        assert np.isclose(sum(allocation),total)
        all_rows.append(dict(color=color,old_ep=int(a.iloc[i].ep),new_ep=int(b.iloc[j].ep),tip_gap_mm=gap[i,j],joint_rms_deg=q[i,j],jaw_gap=jaw[i,j],gap_original_mm=effects[(0,0,0)],gap_added_mm=effects[(1,1,1)],change_mm=total,top_mm=allocation[0],wrist_mm=allocation[1],state_mm=allocation[2]))
        if len(used_a)==8: break
    print(color,len(used_a),flush=True)
    dest='wrist_by_model.csv' if args.wrist_by_model else ('tone.csv' if tone else 'swaps.csv')
    pd.DataFrame(all_rows).to_csv(out/dest,index=False)
