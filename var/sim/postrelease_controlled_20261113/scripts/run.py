import os,json,time,copy,hashlib,subprocess
from pathlib import Path
import numpy as np,cv2,torch,mujoco,pyarrow.parquet as pq
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.live_policy import NativePredictor,model_path,PROMPTS
from lerobot.grad_project.simulation.async_policy import OfflinePolicyWorker,AsyncLiveRollout
os.chdir('/home/eslab/lerobot');P=Path('var/sim/postrelease_controlled_20261113');P.mkdir(exist_ok=True);B=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');cases=json.load(open(B/'cases.json'));profile=json.load(open(B/'wrist_response.json'));data=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[353,372])]).to_pylist();raw={ep:sorted([r for r in data if r['episode_index']==ep],key=lambda r:r['frame_index']) for ep in [353,372]};metas=pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',[353,372])]).to_pylist();meta={r['episode_index']:r for r in metas};torch.set_num_threads(4);yy,xx=np.mgrid[:480,:640];xx=(xx-320)/320;yy=(yy-240)/240;feat=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1);gain=np.clip(np.exp(feat@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);lut=np.array(profile['RGB_LUT']);state_spec=mujoco.mjtState.mjSTATE_INTEGRATION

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

def model_hash(e):
 # Fields governing dynamics, excluding camera and appearance arrays.
 h=hashlib.sha256()
 for k in ['body_pos','body_quat','body_mass','body_inertia','jnt_pos','jnt_axis','jnt_range','geom_pos','geom_quat','geom_size','geom_friction','pair_friction','pair_solref','pair_solimp','actuator_gainprm','actuator_biasprm','actuator_forcerange','dof_damping','qpos0']:
  h.update(k.encode());h.update(getattr(e.model,k).tobytes())
 return h.hexdigest()

write('protocol.json',{'model':str(model_path('865')),'task':2,'seeds':[1030], 'conditions':['expert','current','raw_wrist','previous_camera'], 'fork':'Replay initial real actions until after natural grasp, then red table contact, no finger contact, motion<0.5mm/tick, z<15mm and jaw command>=35 for 3 ticks. Save full integration state.', 'controls':'Same physical model and complete initial integration state; Top unchanged; current=response profile ON; raw_wrist=profile OFF; previous_camera=only wrist camera intrinsics/extrinsics from previous calibration, current response ON.', 'duration_s':20,'chunk':50,'remaining_threshold':.2,'assumed_response_ms':120, 'criteria':{'clearance':'TCP >=8cm above fork TCP and >10cm from red for 10 ticks; NOT exact observe pose', 'yellow_approach':'TCP XY within4cm and Z within6cm of yellow center for10ticks', 'red_regrasp':'bilateral red contact and center Z>35mm for5ticks','red_touch':'any renewed finger contact'}, 'limits':'Two diagnostic scenes, one seed screening. No full task success or real robot validation. Natural release fork differs from earlier manual reset pilot. No default settings changed.'})
results=[];forks=[];predict=NativePredictor({'parent':str(model_path('865')),'processor':str(model_path('865'))})
for ep in [353,372]:
 path=B/f'ep{ep}';cfg=json.load(open(path/'config.json'));ini=next(c for c in cases if c['episode']==ep and c['stage']=='initial');e=Env(path/'scene.xml',cfg);e.reset(ini['state'],ini['blocks']);grasped=False;streak=0;prev=e.block_positions()['red'].copy()
 for f in range(650):
  cmd=np.array(raw[ep][f]['action']);e.step(cmd);both,touch,table=contacts(e);red=e.block_positions()['red'].copy();grasped|=both and red[2]>.035
  good=grasped and table and not touch and red[2]<.015 and np.linalg.norm(red-prev)<.0005 and cmd[5]>=35
  streak=streak+1 if good else 0;prev=red
  if streak>=3:break
 else:raise RuntimeError(f'No natural open/released fork {ep}')
 fork=statevector(e);last=cmd.copy();init=sample(e,-1,last);phash=model_hash(e);forkhash=hashlib.sha256(fork.tobytes()).hexdigest();np.savez_compressed(P/f'ep{ep}_fork.npz',integration_state=fork,last_command=last,after_frame=f)
 forks.append({'episode':ep,'after_frame':f,'initial':init,'integration_sha256':forkhash,'physics_sha256':phash});write('forks.json',forks);print('FORK',ep,f,flush=True)
 for cam in ['top','wrist']:saveim(f'ep{ep}_fork_{cam}.png',e.image(cam));actual(ep,f+1,cam)
 e.close()
 for mode in ['expert','current','raw_wrist','previous_camera']:
  e=Env(path/'scene.xml',cfg);e.response_on=mode!='raw_wrist';cid=e.id('camera','wrist')
  if mode=='previous_camera':
   old=mujoco.MjModel.from_xml_path(str(Path('var/sim/wrist_postgeometry_20261113')/f'ep{ep}'/'scene.xml'));oc=mujoco.mj_name2id(old,mujoco.mjtObj.mjOBJ_CAMERA,'wrist');assert e.model.cam_bodyid[cid]==old.cam_bodyid[oc]
   for field in ['cam_pos','cam_quat','cam_fovy']:getattr(e.model,field)[cid]=getattr(old,field)[oc]
  assert model_hash(e)==phash
  mujoco.mj_setState(e.model,e.data,fork,state_spec);mujoco.mj_forward(e.model,e.data);assert np.array_equal(statevector(e),fork);e.elapsed_steps=0
  saveim(f'ep{ep}_{mode}_start_wrist.png',e.image('wrist'));top=e.image('top');th=hashlib.sha256(top.tobytes()).hexdigest()
  if mode=='expert':top_hash=th
  assert th==top_hash
  predict.seed=1030;predict.reset();requests=[]
  class Capture:
   def reset(self):predict.reset()
   def __call__(self,obs):
    pred=predict(obs)[:,:6];requests.append({'step':e.elapsed_steps,'state':obs['observation.state'].tolist(),'chunk':pred.tolist()});return pred
  run=AsyncLiveRollout(e,OfflinePolicyWorker(Capture()),task=2,seconds=20,threshold=.2,latency_ms=120);run.last_command=last.copy();run.playing=True;trace=[]
  writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-r','10','-i','-','-c:v','libx264','-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(P/f'ep{ep}_{mode}.mp4')],stdin=subprocess.PIPE)
  try:
   for step in range(600):
    if mode=='expert':cmd=last if step<4 else np.array(raw[ep][f+1+step-4]['action']);e.step(cmd)
    else:run.tick();assert run.steps==step+1,run.status;cmd=run.last_command
    rec=sample(e,step,cmd);trace.append(rec)
    if step%3==0:
     im=np.hstack([e.image('top'),e.image('wrist')]);cv2.putText(im,f'ep{ep} {mode} +{(step+1)/30:.1f}s',(8,25),0,.7,(255,255,0),2);writer.stdin.write(im.tobytes())
    if step in [299,599]:print('PROGRESS',ep,mode,step+1,flush=True)
   writer.stdin.close();assert writer.wait()==0
  finally:
   if writer.poll() is None:writer.stdin.close();writer.wait()
   e.close()
  write(f'ep{ep}_{mode}_trace.json',trace);write(f'ep{ep}_{mode}_requests.json',requests);write(f'ep{ep}_{mode}_events.json',run.events)
  tcp=np.array([r['tcp'] for r in trace]);red=np.array([r['blocks']['red'] for r in trace]);yellow=np.array([r['blocks']['yellow'] for r in trace]);touch=np.array([r['red_touch_finger'] for r in trace]);bil=np.array([r['red_bilateral'] for r in trace]);clear=sustained((tcp[:,2]-init['tcp'][2]>=.08)&(np.linalg.norm(tcp-red,axis=1)>.10),10);approach=sustained((np.linalg.norm(tcp[:,:2]-yellow[:,:2],axis=1)<.04)&(np.abs(tcp[:,2]-yellow[:,2])<.06),10);regrasp=sustained(bil&(red[:,2]>.035),5);contact=next((i for i,v in enumerate(touch) if v),None)
  sec=lambda i:None if i is None else (i+1)/30
  result={'episode':ep,'condition':mode,'seed':1030,'fork_after_frame':f,'same_integration_state':True,'same_physics':True,'same_initial_top':True,'clearance_s':sec(clear),'yellow_approach_s':sec(approach),'red_recontact_s':sec(contact),'red_regrasp_lift_s':sec(regrasp),'max_red_xy_displacement_mm':float(np.max(np.linalg.norm(red[:,:2]-np.array(init['blocks']['red'])[:2],axis=1))*1000),'max_tcp_rise_mm':float((tcp[:,2].max()-init['tcp'][2])*1000),'yellow_max_height_mm':float(yellow[:,2].max()*1000),'requests':len(requests),'video':f'ep{ep}_{mode}.mp4'}
  results.append(result);write('results.json',results);print('RESULT',json.dumps(result),flush=True)
print('DONE',flush=True)
