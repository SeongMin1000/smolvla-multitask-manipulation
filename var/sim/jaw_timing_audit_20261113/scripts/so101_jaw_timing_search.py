import json
from pathlib import Path
import numpy as np,pyarrow.parquet as pq
D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');P=Path('var/sim/jaw_timing_audit_20261113');P.mkdir(exist_ok=False)
t=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action']);ep=t['episode_index'].to_numpy();fr=t['frame_index'].to_numpy();q=t['observation.state'].combine_chunks().values.to_numpy().reshape(-1,6)[:,5];a=t['action'].combine_chunks().values.to_numpy().reshape(-1,6)[:,5];hits=[]
for e in np.unique(ep):
 idx=np.where(ep==e)[0];idx=idx[np.argsort(fr[idx])];s=q[idx];act=a[idx];n=len(idx)
 # Reach low state and then open >15 while leaving enough room before episode end.
 low=np.where((s[:-40]<6)&(s[1:-39]>=s[:-40])&(np.maximum.reduce([s[15:-25],s[25:-15],s[40:]])>25))[0]
 chosen=[]
 for f in low:
  if not chosen or f-chosen[-1]>80:chosen.append(int(f))
 for f in chosen:hits.append({'episode':int(e),'low_frame':int(fr[idx[f]]),'low_state':float(s[f]),'q_after15':float(s[f+15]),'q_after40':float(s[f+40]),'command':float(act[f]),'episode_n':n})
print('rows',len(ep),'episodes',len(np.unique(ep)),'candidates',len(hits));print(json.dumps(hits[:40],indent=2));(P/'opening_candidates.json').write_text(json.dumps(hits,indent=2));np.savez_compressed(P/'jaw_timeseries.npz',episode=ep,frame=fr,state=q,action=a)
