import json,subprocess,shutil
from pathlib import Path
import cv2,numpy as np,mujoco,torch
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.live_policy import NativePredictor,model_path,PROMPTS
from lerobot.grad_project.simulation.async_policy import OfflinePolicyWorker,AsyncLiveRollout
P=Path('/home/eslab/lerobot/var/sim/gripper_pose_isolation_20261113');B=P.parent/'joint_wrist_bundle_fixedmasks_20261113';F=P.parent/'postgrasp_fork_20261113';profile=json.load(open(B/'wrist_response.json'));yy,xx=np.mgrid[:480,:640];x=(xx-320)/320;y=(yy-240)/240;feat=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1);gain=np.clip(np.exp(feat@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);lut=np.array(profile['RGB_LUT'])
class Env(SO101Environment):
 def image(self,cam):
  im=super().image(cam)
  if cam=='wrist':
   z=np.clip(im*gain,0,255).astype('uint8');z=np.stack([lut[z[:,:,ch],ch] for ch in range(3)],-1);im=np.clip(cv2.GaussianBlur(z.astype('float32'),(0,0),profile['blur_sigma_px']),0,255).astype('uint8')
  return im
class Predict:
 def reset(self):predict.reset()
 def __call__(self,obs):return predict(obs)[:,:6]
def sustained(mask,n):
 k=0
 for i,v in enumerate(mask):
  k=k+1 if v else 0
  if k>=n:return i-n+1
 return None
state=np.load(F/'ep372_fork.npz');torch.set_num_threads(4);predict=NativePredictor({'parent':str(model_path('865')),'processor':str(model_path('865'))});results=[]
for mode,path in [('before',B/'ep372'),('shared_camera',P/'shared_camera_ep372')]:
 e=Env(path/'scene.xml',json.load(open(path/'config.json')));mujoco.mj_setState(e.model,e.data,state['integration_state'],mujoco.mjtState.mjSTATE_INTEGRATION);mujoco.mj_forward(e.model,e.data);check=np.empty_like(state['integration_state']);mujoco.mj_getState(e.model,e.data,check,mujoco.mjtState.mjSTATE_INTEGRATION);assert np.array_equal(check,state['integration_state']);e.elapsed_steps=0
 predict.seed=1030;predict.reset();run=AsyncLiveRollout(e,OfflinePolicyWorker(Predict()),task=2,seconds=20,threshold=.2,latency_ms=120);run.last_command=state['holding_command'].copy();run.playing=True;trace=[];pads=[e.id('geom',n) for n in ['fixed_pad','moving_pad']];video=P/f'ep372_{mode}_rollout.mp4';writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-r','10','-i','-','-c:v','libx264','-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
 for i in range(600):
  run.tick();assert run.steps==i+1,run.status;red=e.block_positions()['red'];names=[]
  for c in e.data.contact[:e.data.ncon]:
   if c.dist>.0005:continue
   ns=[mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or '' for g in [c.geom1,c.geom2]]
   if 'block_red_geom' in ns:names.extend(ns)
  trace.append({'step':i,'time_s':(i+1)/30,'red':red.tolist(),'tcp':e.data.geom_xpos[pads].mean(0).tolist(),'table':any(n.startswith('table_collision') for n in names),'finger':any(n.startswith(('fixed_pad','moving_pad')) for n in names),'state':e.state().tolist(),'command':run.last_command.tolist()})
  if i%3==0:
   im=np.hstack([e.image('top'),e.image('wrist')]);cv2.putText(im,f'372 {mode} +{(i+1)/30:.1f}s',(8,25),0,.7,(255,255,0),2);writer.stdin.write(im.tobytes())
 writer.stdin.close();assert writer.wait()==0
 red=np.array([r['red'] for r in trace]);tcp=np.array([r['tcp'] for r in trace]);motion=np.r_[0,np.linalg.norm(np.diff(red,axis=0),axis=1)];xy=np.linalg.norm(red[:,:2]-[.269635287782,-.005268642602],axis=1)*1000;rel=sustained(np.array([r['table'] and not r['finger'] for r in trace])&(red[:,2]<.015)&(motion<.0005),15);ret=None
 if rel is not None:
  ri=sustained((tcp[rel:,2]-tcp[rel,2]>.08)&(np.linalg.norm(tcp[rel:]-red[rel:],axis=1)>.10),10)
  if ri is not None:ret=rel+ri
 row={'condition':mode,'seed':1030,'stable_release_s':None if rel is None else (rel+1)/30,'released_xy_error_mm':None if rel is None else float(xy[rel]),'return_clearance_s':None if ret is None else (ret+1)/30,'final_red_xy_error_mm':float(xy[-1]),'requests':run.request_count};results.append(row);(P/f'ep372_{mode}_rollout_trace.json').write_text(json.dumps(trace));(P/f'ep372_{mode}_rollout_events.json').write_text(json.dumps(run.events));(P/'camera_candidate_rollout_results.json').write_text(json.dumps(results,indent=2));print(json.dumps(row),flush=True);e.close()
shutil.copy2('/tmp/so101_gripper_candidate_rollout.py',P/'scripts/so101_gripper_candidate_rollout.py');print('DONE',flush=True)
