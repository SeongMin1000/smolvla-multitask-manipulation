import os,json,time,copy,hashlib,subprocess
from pathlib import Path
import numpy as np,cv2,torch,mujoco,pyarrow.parquet as pq
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.live_policy import NativePredictor,model_path,PROMPTS
from lerobot.grad_project.simulation.async_policy import OfflinePolicyWorker,AsyncLiveRollout
os.chdir('/home/eslab/lerobot');P=Path('var/sim/real_sim_compare_20261114');P.mkdir(exist_ok=True);B=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');cases=json.load(open(B/'cases.json'));profile=json.load(open(B/'wrist_response.json'));data=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[353,372])]).to_pylist();raw={ep:sorted([r for r in data if r['episode_index']==ep],key=lambda r:r['frame_index']) for ep in [353,372]};metas=pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',[353,372])]).to_pylist();meta={r['episode_index']:r for r in metas};torch.set_num_threads(4);yy,xx=np.mgrid[:480,:640];xx=(xx-320)/320;yy=(yy-240)/240;feat=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1);gain=np.clip(np.exp(feat@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);lut=np.array(profile['RGB_LUT']);state_spec=mujoco.mjtState.mjSTATE_INTEGRATION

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


C=Path('var/sim/cumulative_bundle_20261114');provenance=[]
for ep in [353,372]:
 r=meta[ep]
 for cam in ['top','wrist']:
  key='videos/observation.images.'+cam;v=D/f'videos/observation.images.{cam}'/f"chunk-{int(r[key+'/chunk_index']):03d}"/f"file-{int(r[key+'/file_index']):03d}.mp4";ts=max(float(r[key+'/from_timestamp'])-1e-6,0);out=P/f'ep{ep}_real_{cam}.mp4'
  subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{ts:.9f}','-c:v','libdav1d','-i',str(v),'-an','-vf',"trim=start_frame=1:end_frame=1051,select='not(mod(n,3))',setpts=N/(10*TB)",'-frames:v','350','-r','10','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
  provenance.append({'episode':ep,'camera':cam,'source':str(v),'episode_start_timestamp':float(r[key+'/from_timestamp']),'output':str(out),'reference_frames':'1,4,7,...1048; recorded30Hz -> display10Hz'});write('provenance.json',provenance)
  print('REAL',ep,cam,flush=True)
 for mode,src in [('current',B),('cumulative',C)]:
  cfg=json.load(open(src/f'ep{ep}/config.json'));e=Env(src/f'ep{ep}/scene.xml',cfg);ini=next(c for c in cases if c['episode']==ep and c['stage']=='initial');e.reset(ini['state'],ini['blocks']);writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-r','10','-i','-','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(P/f'ep{ep}_replay_{mode}.mp4')],stdin=subprocess.PIPE)
  try:
   for f in range(1050):
    e.step(raw[ep][f]['action'])
    if f%3==0:writer.stdin.write(np.hstack([e.image('top'),e.image('wrist')]).tobytes())
   writer.stdin.close();assert writer.wait()==0
  finally:
   if writer.poll() is None:writer.stdin.close();writer.wait()
   e.close()
  print('REPLAY',ep,mode,flush=True)
write('protocol.json',{'real':'Recorded human/hybrid demonstration from original865 dataset, NOT recorded real865 policy rollout. Episodes353/372 Task2.', 'replay':'Current/cumulative simulator continuously executes action[0:1050]; render after steps1,4,...1048; no policy or forced pose after reset. Real reference video matches observation frame index step+1 at nominal30Hz.', 'model':'Existing cumulative_bundle_20261114 initial-start native865 Task2 videos, seeds1030/1031; dynamics/images evolve closed-loop. Timeline alignment only at start; later poses and task progress can differ from demonstration.', 'display':'Top orWrist cropped from1280x480 combinedsim video; real640x480. Overlay is visualization only; realframes never inputto policy. Recordedframe alignment does not prove physical camera exposure synchronization.', 'seconds':35,'fps':10,'defaults_changed':False})
print('DONE',flush=True)
