import json
from pathlib import Path
import numpy as np
import cv2
import torch
from lerobot.grad_project.simulation.live_policy import NativePredictor,model_path,PROMPTS
P=Path('/home/eslab/lerobot/var/sim/postgrasp_fork_20261113')
torch.set_num_threads(4)
predict=NativePredictor({'parent':str(model_path('865')),'processor':str(model_path('865'))})
rows=[]
for ep,fr in [(353,149),(372,176)]:
    state=np.load(P/f'ep{ep}_fork.npz')['native_state'].astype(np.float32)
    gt=np.load(P/f'ep{ep}_forkprobe_simstate_simimages.npz')['gt']
    images={}
    for cam in ['top','wrist']:
        for source in ['sim','real']:
            file=P/(f'ep{ep}_fork_sim_{cam}.png' if source=='sim' else f'ep{ep}_f{fr}_real_{cam}.png')
            images[source,cam]=cv2.cvtColor(cv2.imread(str(file)),cv2.COLOR_BGR2RGB)
    for seed in [1030,1031,1032]:
        for top,wrist in [('sim','sim'),('real','sim'),('sim','real'),('real','real')]:
            obs={'observation.state':state.copy(),'task':PROMPTS[1],**{f'observation.images.{cam}':images[source,cam].copy() for cam,source in [('top',top),('wrist',wrist)]}}
            predict.seed=seed;predict.reset();pred=predict(obs)[:,:6]
            row={'episode':ep,'seed':seed,'top':top,'wrist':wrist,'mae_first5_deg_50':float(np.abs(pred[:,:5]-gt[:,:5]).mean()),'mae_gripper_native_50':float(np.abs(pred[:,5]-gt[:,5]).mean())}
            rows.append(row)
            np.savez_compressed(P/f'camera_probe_ep{ep}_seed{seed}_{top}top_{wrist}wrist.npz',pred=pred,gt=gt,state=state)
            print(json.dumps(row),flush=True)
(P/'camera_probe_rows.json').write_text(json.dumps(rows,indent=2))
summary=[]
for ep in [353,372]:
    for top,wrist in [('sim','sim'),('real','sim'),('sim','real'),('real','real')]:
        v=[r['mae_first5_deg_50'] for r in rows if r['episode']==ep and r['top']==top and r['wrist']==wrist]
        summary.append({'episode':ep,'top':top,'wrist':wrist,'mean_mae_deg':float(np.mean(v)),'min_mae_deg':min(v),'max_mae_deg':max(v)})
(P/'camera_probe_summary.json').write_text(json.dumps(summary,indent=2))
print('DONE',flush=True)
