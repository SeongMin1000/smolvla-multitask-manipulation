import os,json,time,copy,hashlib,subprocess
from pathlib import Path
import numpy as np,cv2,torch,mujoco,pyarrow.parquet as pq
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.live_policy import NativePredictor,model_path,PROMPTS
from lerobot.grad_project.simulation.async_policy import OfflinePolicyWorker,AsyncLiveRollout
os.chdir('/home/eslab/lerobot');P=Path('var/sim/expanded_scenes_20261114');P.mkdir(exist_ok=True);B=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');cases=json.load(open(B/'cases.json'));profile=json.load(open(B/'wrist_response.json'));data=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[365,389,411,435,459,483,507,531])]).to_pylist();raw={ep:sorted([r for r in data if r['episode_index']==ep],key=lambda r:r['frame_index']) for ep in [365,389,411,435,459,483,507,531]};metas=pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',[365,389,411,435,459,483,507,531])]).to_pylist();meta={r['episode_index']:r for r in metas};torch.set_num_threads(4);yy,xx=np.mgrid[:480,:640];xx=(xx-320)/320;yy=(yy-240)/240;feat=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1);gain=np.clip(np.exp(feat@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);lut=np.array(profile['RGB_LUT']);state_spec=mujoco.mjtState.mjSTATE_INTEGRATION

def write(n,x):(P/n).write_text(json.dumps(x,indent=2))
def saveim(name,im):cv2.imwrite(str(P/name),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
def actual(ep,fr,cam):
 r=meta[ep];key='videos/observation.images.'+cam;v=D/f'videos/observation.images.{cam}'/f"chunk-{int(r[key+'/chunk_index']):03d}"/f"file-{int(r[key+'/file_index']):03d}.mp4";ts=float(r[key+'/from_timestamp'])+fr/30;proc=subprocess.run(['ffmpeg','-v','error','-ss',str(ts),'-c:v','libdav1d','-i',str(v),'-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True);im=np.frombuffer(proc.stdout,np.uint8).reshape(480,640,3).copy();saveim(f'ep{ep}_f{fr}_real_{cam}.png',im);return im
class Env(SO101Environment):
 def image(self,cam):
  im=super().image(cam)
  if cam=='wrist' and getattr(self,'response_on',True):
   a=np.clip(im*gain,0,255).astype('uint8');out=np.stack([lut[a[:,:,ch],ch] for ch in range(3)],-1);im=np.clip(cv2.GaussianBlur(out.astype('float32'),(0,0),profile['blur_sigma_px']),0,255).astype('uint8')
  return im

def contacts(e):
 names=[];sides=set()
 for cc in e.data.contact[:e.data.ncon]:
  if cc.dist>.0005:continue
  ns=[mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or '' for g in [cc.geom1,cc.geom2]]
  if 'block_red_geom' in ns:
   names.extend(ns)
   for n in ns:
    if n.startswith('fixed_pad'):sides.add('fixed')
    if n.startswith('moving_pad'):sides.add('moving')
 return len(sides)==2,bool(sides),any(n.startswith('table_collision') for n in names)
def statevector(e):
 a=np.empty(mujoco.mj_stateSize(e.model,state_spec));mujoco.mj_getState(e.model,e.data,a,state_spec);return a

def sample(e,step,command):
 both,touch,table=contacts(e);pads=[e.id('geom',n) for n in ['fixed_pad','moving_pad']];tcp=e.data.geom_xpos[pads].mean(0);return {'step':step,'time_s':(step+1)/30,'state':e.state().tolist(),'command':np.array(command).tolist(),'tcp':tcp.tolist(),'blocks':{k:v.tolist() for k,v in e.block_positions().items()},'red_bilateral':both,'red_touch_finger':touch,'red_touch_table':table}

def sustained(mask,n):
 count=0
 for i,v in enumerate(mask):
  count=count+1 if v else 0
  if count>=n:return i-n+1
 return None


def colour_contacts(e,colour):
 sides=set();table=False
 for cc in e.data.contact[:e.data.ncon]:
  if cc.dist>.0005:continue
  ns=[mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_GEOM,int(g)) or '' for g in [cc.geom1,cc.geom2]]
  if 'block_'+colour+'_geom' in ns:
   table|=any(n.startswith('table_collision') for n in ns)
   for n in ns:
    if n.startswith('fixed_pad'):sides.add('fixed')
    if n.startswith('moving_pad'):sides.add('moving')
 return len(sides)==2, bool(sides),table

def metrics(trace,initial,start):
 red=np.array([r['blocks']['red'] for r in trace]);tcp=np.array([r['tcp'] for r in trace]);yellow=np.array([r['blocks']['yellow'] for r in trace]);bil=np.array([r['red_bilateral'] for r in trace]);touch=np.array([r['red_touch_finger'] for r in trace]);cmd=np.array([r['command'] for r in trace]);goal=np.array([.269635287782,-.005268642602]);dist=np.linalg.norm(red[:,:2]-goal,axis=1)
 grasp=sustained(bil&(red[:,2]>.035),5);release=0 if start=='postrelease' else None;motion=np.r_[0,np.linalg.norm(np.diff(red,axis=0),axis=1)]
 if grasp is not None and start=='initial':
  inside=(abs(red[:,0]-goal[0])<.05)&(abs(red[:,1]-goal[1])<.10);mask=np.array([r['red_touch_table'] for r in trace])&~touch&(red[:,2]<.015)&(motion<.0005)&(cmd[:,5]>=35)&inside;mask[:grasp+1]=False;release=sustained(mask,15)
 clear=approach=regrasp=recontact=ylift=None
 if release is not None:
  z0=initial['tcp'][2] if start=='postrelease' else tcp[release,2]
  def after(mask,n):
   k=sustained(mask[release:],n);return None if k is None else release+k
  clear=after((tcp[:,2]-z0>=.08)&(np.linalg.norm(tcp-red,axis=1)>.10),10)
  approach=after((np.linalg.norm(tcp[:,:2]-yellow[:,:2],axis=1)<.04)&(abs(tcp[:,2]-yellow[:,2])<.06),10)
  regrasp=after(bil&(red[:,2]>.035),5);recontact=after(touch,1);ylift=after(np.array([r['yellow_bilateral'] for r in trace])&(yellow[:,2]>.035),10)
 sec=lambda x:None if x is None else (x+1)/30
 return {'red_grasp_s':sec(grasp) if start=='initial' else None,'red_placed_s':sec(release) if start=='initial' else 0.,'clearance_s':sec(clear),'yellow_approach_s':sec(approach),'yellow_bilateral_lift_s':sec(ylift),'red_recontact_s':sec(recontact),'red_regrasp_s':sec(regrasp),'red_goal_error_at_release_mm':None if release is None else float(dist[release]*1000),'red_final_goal_error_mm':float(dist[-1]*1000),'red_max_z_mm':float(red[:,2].max()*1000),'yellow_max_z_mm':float(yellow[:,2].max()*1000),'max_red_xy_displacement_mm':float(np.linalg.norm(red[:,:2]-np.array(initial['blocks']['red'])[:2],axis=1).max()*1000)}

