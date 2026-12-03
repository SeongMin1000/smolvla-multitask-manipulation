import sys, json
from pathlib import Path
import h5py,numpy as np,pandas as pd
from lerobot.grad_project.training import train_five_block_baseline as base
out=Path(__file__).resolve().parent
root=Path('/mnt/sda1/lerobot_experiments/panda_adaptive500_expertonly_150k_20261120')
m=json.load(open(root/'split.json'));run=json.load(open(root/'train/run.json'));assert run['task_samples_per_step']=={'slot':16,'stack':16}
base.SEED=m['seed']; phase_lookup=np.zeros(max(e['end'] for e in m['episodes']),np.int8)
rows=[]
for e in m['episodes']:
 if e['split']!='train':continue
 with h5py.File(Path(m['raw_source'])/e['source_file']) as f:
  phase=f['phase'][:e['frames']]
 mask=np.isin(phase,[b'small_lift',b'transport',b'descend_place'])
 opens=(phase==b'release') & np.r_[True,phase[:-1]!=b'release']
 assert opens.sum()==5
 mask|=opens
 phase_lookup[e['start']:e['end']]=np.where(mask,2,1) if e['task']=='slot' else 3
 rows.append(dict(episode=e['episode_index'],task=e['task'],frames=len(mask),placement=int(mask.sum())))
d=pd.DataFrame(rows);d.to_csv(out/'panda_episodes.csv',index=False)
print(d.groupby('task')[['frames','placement']].sum(),flush=True)
counts=np.zeros(4,dtype=np.int64)
for batch in base.BalancedBatches(m['episodes'],run['steps']):
 counts+=np.bincount(phase_lookup[batch],minlength=4)
assert counts[0]==0 and counts[1]+counts[2]==counts[3]==2400000
print('reconstructed counts (unused, other slot, placement slot, stack):',counts,flush=True)
print('sampled exposure',counts[2]/sum(counts),flush=True)
roll=root/'train/rollout_150000';summ=json.load(open(roll/'summary.json'))
lift=[]
for e in summ['episodes']:
 tr=json.load(open(roll/f"trace_{e['episode']:03}.json"))
 for c in ['red','yellow','wood','green','blue']:
  z=np.array([f['geometry']['positions'][c][2] for f in tr]);raised=z>=z[0]+.02
  lift.append(dict(episode=e['episode'],task=e['task'],color=c,sustained_2cm=bool(any(np.convolve(raised.astype(int),np.ones(10),'valid')==10)),max_lift_mm=(z.max()-z[0])*1000,placed=c in e['placed_order']))
ld=pd.DataFrame(lift);ld.to_csv(out/'panda_full_rollout.csv',index=False);print(ld.groupby(['task','color'])[['sustained_2cm','placed']].sum())
