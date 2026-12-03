import json
from pathlib import Path
import numpy as np,cv2,torch
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.live_policy import NativePredictor,model_path,PROMPTS
P=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');G=Path('var/sim/geometry_correction_20261113');cases=json.load(open(P/'cases.json'));profile=json.load(open(P/'wrist_response.json'));torch.set_num_threads(4);rows=[]
def rgb(path):return cv2.cvtColor(cv2.imread(str(path)),cv2.COLOR_BGR2RGB)
def response(im):
 y,x=np.mgrid[:480,:640];x=(x-320)/320;y=(y-240)/240;feat=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1);gain=np.clip(np.exp(feat@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);a=np.clip(im*gain,0,255).astype('uint8');lut=np.array(profile['RGB_LUT']);out=np.stack([lut[a[:,:,ch],ch] for ch in range(3)],-1);return np.clip(cv2.GaussianBlur(out.astype('float32'),(0,0),profile['blur_sigma_px']),0,255).astype('uint8')
(P/'probe_protocol.json').write_text(json.dumps({'model':str(model_path('865')),'prompt':PROMPTS[1],'seeds':[1030,1031,1032],'conditions':['before','geometry','appearance','response_only'],'states':'Same recorded native states and noise; Top changes for geometry because arm pose changes; appearance only changes wrist RGB. No images from real video fed to these conditions.','selection':'Assess release and initial/pickup first5 MAE and commonFK40 height. Fit chosen from images only, no policy retuning. Static predictions, not success.'},indent=2));predict=NativePredictor({'parent':str(model_path('865')),'processor':str(model_path('865'))})
for ep in [353,372]:
 fb=Path(f'var/sim/wrist_refine_color_guarded_20261112/ep{ep}');fk=SO101Environment(fb/'color_only_scene.xml',json.load(open(fb/'color_only_config.json')),render=False);pads=[fk.id('geom',n) for n in ['fixed_pad','moving_pad']]
 for c in [c for c in cases if c['episode']==ep]:
  f=c['frame'];z=np.load(G/f'policy_ep{ep}_f{f}_seed1030_after.npz');s=z['state'];gt=z['gt'];fk.set_pose(s);z0=float(fk.data.geom_xpos[pads].mean(0)[2]);fk.set_pose(gt[39]);gtdz=float((fk.data.geom_xpos[pads].mean(0)[2]-z0)*100);prefix=f'ep{ep}_f{f}'
  for cond in ['before','geometry','appearance','response_only']:
   tag='before' if cond in ['before','response_only'] else 'after';top=rgb(P/f'{prefix}_{tag}_top.png');wrist=rgb(P/f'{prefix}_{tag}_wrist.png')
   if cond in ['appearance','response_only']:wrist=response(wrist)
   if cond=='appearance':assert np.array_equal(wrist,rgb(P/f'{prefix}_appearance_wrist.png'))
   if cond=='response_only':cv2.imwrite(str(P/f'{prefix}_response_only_wrist.png'),cv2.cvtColor(wrist,cv2.COLOR_RGB2BGR))
   obs={'observation.state':s.copy(),'observation.images.top':top,'observation.images.wrist':wrist,'task':PROMPTS[1]}
   for seed in [1030,1031,1032]:
    predict.seed=seed;predict.reset();pred=predict(obs)[:,:6];fk.set_pose(pred[39]);dz=float((fk.data.geom_xpos[pads].mean(0)[2]-z0)*100);row={'episode':ep,'frame':f,'stage':c['stage'],'condition':cond,'seed':seed,'mae_first5_deg':float(np.abs(pred[:,:5]-gt[:,:5]).mean()),'commonFK_dz40_cm':dz,'commonFK_height_error_cm':abs(dz-gtdz),'commonFK_GT_dz40_cm':gtdz};rows.append(row);np.savez_compressed(P/f'policy_ep{ep}_f{f}_seed{seed}_{cond}.npz',state=s,gt=gt,pred=pred)
  (P/'probe_results.json').write_text(json.dumps(rows,indent=2));print(ep,f,'done',flush=True)
 fk.close()
summ=[]
for ep in [353,372,'all']:
 for stage in ['initial','pickup','release']:
  for cond in ['before','geometry','appearance','response_only']:
   rr=[r for r in rows if (ep=='all' or r['episode']==ep) and r['stage']==stage and r['condition']==cond];summ.append({'episode':ep,'stage':stage,'condition':cond,**{k:float(np.mean([r[k] for r in rr])) for k in ['mae_first5_deg','commonFK_dz40_cm','commonFK_height_error_cm']}})
(P/'probe_summary.json').write_text(json.dumps(summ,indent=2));print('DONE',flush=True)
