"""Join release-phase predictions to recorded gripper poses at the onset of grasp."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

out=Path(__file__).resolve().parent
sys.path.insert(0,str(Path.cwd()/'project/scripts/tools'))
from analyze_smolvla_descent_slot_direction import URDFFK

geom=json.loads((out.parent/'575_task1_center_bias_100ep_20261117/manifest.json').read_text())['geometry']
fk=URDFFK(geom['urdf'])
normal=np.array(geom['table_plane_normal'])
plane=np.eye(3)-np.outer(normal,normal)
poses=pd.read_csv(out.parent/'task1_paths_353_vs_120/cycles.csv')
rows=[]
for source,name in [('old','real'),('new','added')]:
    pred=pd.read_csv(out/f'{name}_release.csv')
    pred['ep_local']=pred.ep
    if source=='new':
        pred.ep+=625
    p=pred.merge(poses[poses.source==source][['ep','color','start']],on=['ep','color'],validate='one_to_one')
    assert len(p)==len(pred)
    ids=p.ep.unique()
    raw=ds.dataset('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017/data',format='parquet').to_table(columns=['episode_index','frame_index','observation.state'],filter=ds.field('episode_index').isin(ids)).to_pandas().set_index(['episode_index','frame_index'])
    for r in p.itertuples():
        row=dict(source=name,ep=r.ep_local,color=r.color,joint=r.joint,single=r.single,gap=r.difference)
        for label,frame in [('grasp',r.start),('query',r.frame)]:
            t=fk.transform(np.asarray(raw.at[(r.ep,frame),'observation.state']))
            row[label+'_reach_mm']=np.linalg.norm(t[:3,3]@plane)*1000
            row[label+'_tilt_deg']=np.degrees(np.arccos(np.clip(abs(t[:3,2]@normal),0,1)))
        rows.append(row)
d=pd.DataFrame(rows)
d['within_color_distance_group']=d.groupby(['source','color']).grasp_reach_mm.transform(lambda x: pd.qcut(x,3,labels=['near','middle','far']))
d.to_csv(out/'grasp_reach.csv',index=False)
for name,g in d.groupby('source'):
    print(name,len(g))
    cols=['grasp_reach_mm','grasp_tilt_deg','query_tilt_deg','joint','single','gap']
    balanced=g.groupby(['color','within_color_distance_group'],observed=True)[cols].mean().groupby(level=1).mean()
    print(balanced.round(2).to_string())
    print('far minus near per-color')
    print(g.groupby(['color','within_color_distance_group'],observed=True).joint.mean().unstack().eval('far - near').round(2))
    # Rank correlations adjusted for differences in average distance and error between colors.
    ranks=g.groupby('color')[cols].rank(pct=True)
    ranks-=ranks.groupby(g.color).transform('mean')
    print(ranks.corr().loc['grasp_reach_mm'].round(3))
