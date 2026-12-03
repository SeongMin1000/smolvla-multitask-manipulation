import json,sys
from pathlib import Path
import numpy as np,pandas as pd,torch,pyarrow.dataset as ds
out=Path(__file__).resolve().parent
root=Path.cwd()
old=root/'var/research/575_task1_center_bias_100ep_20261117'
sys.path[:0]=[str(old),str(root/'project/scripts/tools')]
from source import center_metrics
from analyze_smolvla_gradient_conflict import prepare_torch_batch
from analyze_smolvla_descent_slot_direction import URDFFK
from evaluate_smolvla_descent import load_policy_preserving_checkpoint_dtype
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.factory import make_pre_post_processors
m=json.load(open(old/'manifest.json'));src=Path(m['data_root'])
path=next((Path.home()/'.cache/huggingface/hub/models--eslab1234--smolvla_task1_5blocks_v3_330ep_fullft_b16_150k_v1/snapshots').glob('*/model.safetensors')).parent
torch.set_num_threads(4);torch.backends.cuda.matmul.allow_tf32=False;torch.backends.cudnn.allow_tf32=False
policy=load_policy_preserving_checkpoint_dtype(path,'cuda').float().eval()
pre,post=make_pre_post_processors(policy.config,pretrained_path=str(path))
dataset=LeRobotDataset('eslab1234/'+src.name,root=src,return_uint8=True)
filt=ds.field('episode_index').isin(m['chosen_episodes'])
raw=ds.dataset(src/'data',format='parquet').to_table(columns=['episode_index','frame_index','action'],filter=filt).to_pandas()
actions={ep:np.stack(p.sort_values('frame_index').action) for ep,p in raw.groupby('episode_index')}
fk=URDFFK(m['geometry']['urdf']);n=np.array(m['geometry']['table_plane_normal']);proj=np.eye(3)-np.outer(n,n)
refs=pd.read_csv(old/'target_references.csv').query("offset==0 and task=='Task2'").set_index('color')
plans=[(i,c) for i,c in enumerate(m['plan']) if c['draw']==0]
prev=np.load(old/'actions.npy',mmap_mode='r');rows=[]
for st in range(0,len(plans),4):
 group=plans[st:st+4];samples=[dataset[c['index']] for i,c in group]
 for sample,(_,c) in zip(samples,group):assert (int(sample['episode_index']),int(sample['frame_index']))==(c['episode'],c['frame'])
 batch=prepare_torch_batch(samples,pre,torch.device('cuda'));batch.pop('action',None)
 noise=torch.stack([torch.randn(50,32,generator=torch.Generator().manual_seed(c['seed'])) for i,c in group]).cuda()
 policy.reset()
 with torch.inference_mode():pred=post(policy.predict_action_chunk(batch,noise=noise)).cpu().numpy()
 assert np.isfinite(pred).all()
 for q,(i,c) in zip(pred,group):
  end=c['release']-c['frame'];tp=fk.points(actions[c['episode']][c['release']-14:c['release']+1]);target=refs.loc[c['color'],['x_m','y_m','z_m']].to_numpy(float)
  row={k:c[k] for k in ['episode','color','protocol','seed']}
  for label,a in [('single',q),('joint',prev[i])]:
   met=center_metrics(fk.points(a[end-14:end+1]),tp,target,proj)
   row[label]=met['signed_center_mm']
  rows.append(row)
 if st%200==0: print(st,flush=True)
d=pd.DataFrame(rows);d['difference']=d.joint-d.single;d.to_csv(out/'paired.csv',index=False)
rng=np.random.default_rng(42)
for prot,g in d.groupby('protocol'):
 b=g.groupby('episode')[['single','joint','difference']].mean();arr=b.difference.to_numpy();print(prot,b.mean().round(3).to_dict(),'95%',np.quantile(arr[rng.integers(len(arr),size=(10000,len(arr)))].mean(1),[.025,.975]),flush=True)
 print(g.groupby('color')[['single','joint','difference']].mean().round(2))
