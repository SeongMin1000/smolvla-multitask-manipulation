import json
from pathlib import Path
import numpy as np
import pandas as pd
from lerobot.datasets.lerobot_dataset import LeRobotDataset
out=Path(__file__).resolve().parent
added=Path.home()/'.cache/huggingface/lerobot/eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged'
merged=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
d=pd.read_csv(out/'added_release.csv')
datasets=[LeRobotDataset('eslab1234/'+name,root=p,return_uint8=True) for p,name in [(added,added.name),(merged,'multitask_5blocks_v3_865ep_trimmed_merged')]]
metadata=[pd.read_parquet(p/'meta/episodes').set_index('episode_index') for p in [added,merged]]
rows=[]
for r in d.itertuples():
    s1,s2=[ds[int(md.loc[ep].dataset_from_index)+r.frame] for ds,md,ep in zip(datasets,metadata,[r.ep,625+r.ep])]
    assert np.array_equal(s1['observation.state'],s2['observation.state']) and s1['task']==s2['task']
    row={'ep':r.ep,'frame':r.frame}
    for view in ['top','wrist']:
        key='observation.images.'+view
        a,b=s1[key].numpy(),s2[key].numpy()
        row[view+'_mae']=np.abs(a.astype(float)-b).mean()
        row[view+'_contrast']=a.std()
    rows.append(row)
pd.DataFrame(rows).to_csv(out/'input_check.csv',index=False)
print(pd.DataFrame(rows).describe())
