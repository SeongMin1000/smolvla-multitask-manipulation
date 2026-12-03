from pathlib import Path
import json,sys
import numpy as np,pandas as pd,pyarrow.dataset as ds
out=Path(__file__).resolve().parent;sys.path.insert(0,str(Path.cwd()/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK
geo=json.load(open('outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1/direction_evaluation/validation.json'));fk=URDFFK(geo['urdf'])
d=pd.read_csv(out/'cycles.csv');pair=pd.read_csv(out/'matched.csv')
old=pd.read_csv(out.parent/'575_demo_placement_audit_20261122/all_cycles.csv').query('task==2')
ev=pd.concat([d[['ep','color','source','event']],old.rename(columns={'episode':'ep','release':'event'}).assign(source='tower')[['ep','color','source','event']]]).astype({'event':int})
tab=ds.dataset('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017/data',format='parquet').to_table(columns=['episode_index','frame_index','action','observation.state'],filter=ds.field('episode_index')<745).to_pandas().rename(columns={'episode_index':'ep','frame_index':'event'})
ev=ev.merge(tab,on=['ep','event'],validate='many_to_one')
rows=[]
for k in ['action','observation.state']:
 for off in [0,.02,-.02]:
  xyz=fk.points(np.stack(ev[k]),off)*1000
  for plane,normal in [('table',np.array(geo['table_plane_normal'])),('base',np.array([0.,0.,1.]))]:
   x=xyz@(np.eye(3)-np.outer(normal,normal))
   e=ev[['ep','color','source']].copy();e[['x','y','z']]=x
   med=e.groupby(['source','color'])[['x','y','z']].median()
   for c,p in pair.groupby('color'):
    src=e[e.color==c].set_index('ep');delta=src.loc[p.new_ep,['x','y','z']].to_numpy()-src.loc[p.old_ep,['x','y','z']].to_numpy()
    for ref in ['layer','red_base']:
     axis=(med.loc['tower',c if ref=='layer' else 'Red']-med.loc['old',c]).to_numpy();axis/=np.linalg.norm(axis)
     rows.append(dict(color=c,signal=k,offset_mm=off*1000,plane=plane,reference=ref,shift_mm=np.median(delta@axis)))
pd.DataFrame(rows).to_csv(out/'sensitivity.csv',index=False);print(pd.DataFrame(rows).groupby('color').shift_mm.agg(['min','max']).round(1))
