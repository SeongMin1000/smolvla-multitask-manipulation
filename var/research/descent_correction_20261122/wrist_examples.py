from pathlib import Path
import json
import pandas as pd
import numpy as np
from PIL import Image, ImageDraw
from lerobot.datasets.lerobot_dataset import LeRobotDataset
out=Path(__file__).resolve().parent
m=json.loads((out.parent/'575_task1_center_bias_100ep_20261117/manifest.json').read_text())
paths=[Path(m['data_root']),Path.home()/'.cache/huggingface/lerobot/eslab1234/smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged']
data=[LeRobotDataset('eslab1234/'+p.name,root=p,return_uint8=True) for p in paths]
windows=[pd.read_csv(out/(n+'_release.csv')).set_index(['color','ep']) for n in ['real','added']]
meta=[pd.read_parquet(p/'meta/episodes').set_index('episode_index') for p in paths]
d=pd.read_csv(out/'swaps.csv').sort_values('tip_gap_mm').drop_duplicates('color')
sheet=Image.new('RGB',(960,210*len(d)),'white');draw=ImageDraw.Draw(sheet)
for i,r in enumerate(d.itertuples()):
    for j,ep in enumerate([r.old_ep,r.new_ep]):
        f=windows[j].loc[r.color,ep]['frame']
        s=data[j][int(meta[j].loc[ep,'dataset_from_index']+f)]
        for k,cam in enumerate(['top','wrist']):
            im=s['observation.images.'+cam].permute(1,2,0).numpy()
            sheet.paste(Image.fromarray(im).resize((240,180)),((j*2+k)*240,i*210+25))
            draw.text(((j*2+k)*240+2,i*210+4),f"{r.color} {'Original' if j==0 else 'Later'} {ep} / {cam}",fill='black')
sheet.save(out/'matched_inputs.jpg',quality=90)
