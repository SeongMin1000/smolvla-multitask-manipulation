"""Film only the measured inward slot placements and verify the replay against stored block trajectories."""
import os
import csv
import json
import random
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from lerobot.grad_project.training import train_panda_rgb_pair as train

out=Path(__file__).resolve().parent
site=out.parents[1]/'sites/panda-rgb-rollout-10k/dist/fullft-30k-bias'
media=site/'media'
run=Path('/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201')
shard=int(sys.argv[1])
torch.set_num_threads(int(os.environ.get("PANDA_CPU_THREADS","2")))
torch.cuda.set_per_process_memory_fraction(.17)
ds,_,_=train.paired_dataset()
model=train.base.load_hybrid_checkpoint(run/'checkpoints/030000').eval()
pre,post=train.base.make_smolvla_pre_post_processors(model.config,ds.meta.stats)
events={}
for row in csv.DictReader((out/'events.csv').open()):
    if row['stage']=='opening' and row['task']=='slot':
        events.setdefault((row['seed'],row['color']),int(row['step']))
selected={}
for r in csv.DictReader((out/'same_layout_demo.csv').open()):
    if r['color'] in ('red','green') and float(r['toward'])>0 and r['correct_order']=='True':
        selected.setdefault(int(r['seed']),[]).append((r,events[r['seed'],r['color']]))
seeds=sorted(selected,key=lambda s:-max(float(r['toward']) for r,t in selected[s]))
class Finished(Exception): pass

for seed in (list(map(int,sys.argv[2:])) or seeds[shard::2]):
    with np.load(run/'heldout/030000'/f'{seed}-slot.npz') as npz:
        original=npz['pos']
    clips={}
    for r,t in selected[seed]:
        color=r['color']; stem=f'{seed}-{color}'
        if (media/(stem+'.json')).exists():
            continue
        clips[color]={'start':max(1,t-60),'end':min(len(original),t+30),'t':t,'stem':stem,'row':r,
                      'encoder':None,'frames':0,'max_error':0.0}
    if not clips: continue
    last=max(c['end'] for c in clips.values())
    tick=0
    snapshots={}
    deferred=bool(os.environ.get("PANDA_DEFER_RENDER"))
    def encode(c,frame,index):
        if c['encoder'] is None:
            tmp=media/(c['stem']+'.partial.mp4')
            c['encoder']=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo',
                '-pixel_format','rgb24','-video_size','1024x512','-framerate','20','-i','pipe:0','-an',
                '-c:v','libx264','-threads','2','-preset','veryfast','-crf','21','-g','20','-pix_fmt',
                'yuv420p','-movflags','+faststart',str(tmp)],stdin=subprocess.PIPE)
        c['encoder'].stdin.write(frame.tobytes())
        c['frames']+=1
        if index==c['t']:
            Image.fromarray(frame).save(media/(c['stem']+'.jpg'),quality=92)
    def record(env,obs,geo,action):
        global tick
        tick+=1
        active=[c for c in clips.values() if c['start']<=tick<=c['end']]
        if active:
            xyz=np.array([geo['positions'][v] for v in train.COLORS])
            error=float(np.linalg.norm(xyz-original[tick-1],axis=1).max()*1000)
            if deferred:
                snapshots[tick]=env.sim.get_state().flatten().copy()
            frame=None if deferred else np.ascontiguousarray(np.concatenate(train.view(env),axis=1))
            for c in active:
                c['max_error']=max(c['max_error'],error)
                if frame is not None:
                    encode(c,frame,tick)
        if tick>=last and deferred:
            for index,state in snapshots.items():
                env.sim.set_state_from_flattened(state)
                env.sim.forward()
                frame=np.ascontiguousarray(np.concatenate(train.view(env),axis=1))
                for c in clips.values():
                    if c['start']<=index<=c['end']:
                        encode(c,frame,index)
        if tick>=last: raise Finished
    random.seed(train.SEED+seed);np.random.seed(train.SEED+seed)
    try:
        train.rollout(model,pre,post,seed,'slot',observe_step=record)
    except Finished:
        pass
    finally:
        for c in clips.values():
            if c['encoder'] is not None:
                c['encoder'].stdin.close()
                if c['encoder'].wait()!=0:raise RuntimeError('ffmpeg failed')
    assert tick==last
    for color,c in clips.items():
        assert c['frames']==c['end']-c['start']+1
        r=c['row'];stem=c['stem']
        if c['max_error']>0.25:
            print('unmatched',stem,c['max_error'],flush=True)
            (media/(stem+'.partial.mp4')).unlink(missing_ok=True)
            continue
        (media/(stem+'.partial.mp4')).replace(media/(stem+'.mp4'))
        info=dict(id=stem,seed=seed,color=color,offset=float(r['toward']),demo=float(r['extra_toward_opening_mm']),
                  success=r['success']=='True',placed=r['final_at_goal']=='True',openingFrame=c['t']-c['start'],
                  openingStep=c['t'],firstStep=c['start'],frames=c['frames'],replayMaxErrorMm=c['max_error'],
                  y=np.round(original[c['start']-1:c['end'],train.COLORS.index(color),1]*1000,2).tolist())
        (media/(stem+'.json')).write_text(json.dumps(info))
        print('verified',stem,round(c['max_error'],4),flush=True)
