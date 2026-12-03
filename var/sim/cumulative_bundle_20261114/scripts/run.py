import os,json,time,copy,hashlib,subprocess
from pathlib import Path
import numpy as np,cv2,torch,mujoco,pyarrow.parquet as pq
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.live_policy import NativePredictor,model_path,PROMPTS
from lerobot.grad_project.simulation.async_policy import OfflinePolicyWorker,AsyncLiveRollout
os.chdir('/home/eslab/lerobot');P=Path('var/sim/cumulative_bundle_20261114');P.mkdir(exist_ok=True);B=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');cases=json.load(open(B/'cases.json'));profile=json.load(open(B/'wrist_response.json'));data=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[353,372])]).to_pylist();raw={ep:sorted([r for r in data if r['episode_index']==ep],key=lambda r:r['frame_index']) for ep in [353,372]};metas=pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',[353,372])]).to_pylist();meta={r['episode_index']:r for r in metas};torch.set_num_threads(4);yy,xx=np.mgrid[:480,:640];xx=(xx-320)/320;yy=(yy-240)/240;feat=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1);gain=np.clip(np.exp(feat@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);lut=np.array(profile['RGB_LUT']);state_spec=mujoco.mjtState.mjSTATE_INTEGRATION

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

write('protocol.json',{'model':str(model_path('865')),'task':2,'seeds':[1030,1031],'episodes':[353,372],'conditions':{'current':'Frozen 20261113 joint/contact/per-episodecamera/wrist-response bundle','cumulative':'Same bundle and response + historical smooth UV surface texture from return_surface_texture_20261111 + red material from return_threeway_20261111. No new fitting. No rejected joint/camera/friction changes. This exact cross-generation combination was not in previous recorded comparisons.'},'starts':{'initial':'Reset to recorded initial native pose + image-derived initial layout, then model only for35s (includes grasp).','postrelease':'Full natural-replay integration states from postrelease_controlled_20261113 afterframes317/345, then model only20s.'},'runtime':{'chunk':50,'latest_only':True,'remaining_threshold':.2,'assumed_latency_ms':120,'fps':30},'metrics':'Red grasp=bilateralcontact Zcenter>35mm5ticks; placement aftergrasp=redcenterinside20x10cmgoal, tablecontact/no finger, Z<15mm, motion<.5mm/tick, opencommand>=35 for15ticks. Clearance=TCP rise8cm afterrelease and >10cm fromred for10ticks (not exactobserve). Yellowapproach XY<4cm,Zdifference<6cm for10ticks. Yellowlift=bilateralcontact Z>35mm10ticks. Redregrasp=bilateral Z>35mm5ticks afterrelease.','limits':'Two historical/calibration scenes and two noise seeds; diagnostic only, not independent test set or full five-block/real-robot success. Joint/camera parameters held; appearance changes both Top and Wrist rendered pixels. Response/texture interactions are part of this candidate, not assumed beneficial. No image substitution, FSM, welding orforced return. No defaults changed.'})
predict=NativePredictor({'parent':str(model_path('865')),'processor':str(model_path('865'))});results=[];initchecks=[]
for start in ['postrelease','initial']:
 for ep in [353,372]:
  cfg=json.load(open(B/f'ep{ep}/config.json'));warm=Env(B/f'ep{ep}/scene.xml',cfg)
  if start=='postrelease':
   z=np.load(Path('var/sim/postrelease_controlled_20261113')/f'ep{ep}_fork.npz');fork=z['integration_state'];last=z['last_command']
   mujoco.mj_setState(warm.model,warm.data,fork,state_spec);mujoco.mj_forward(warm.model,warm.data)
  else:
   c=next(c for c in cases if c['episode']==ep and c['stage']=='initial');warm.reset(c['state'],c['blocks']);fork=statevector(warm);last=np.array(c['state'])
  init=sample(warm,-1,last);warm.close();sha=hashlib.sha256(fork.tobytes()).hexdigest();np.savez_compressed(P/f'ep{ep}_{start}_fork.npz',integration_state=fork,last_command=last);nsteps=600 if start=='postrelease' else 1050
  for seed in [1030,1031]:
   for mode in ['current','cumulative']:
    stem=f'ep{ep}_{start}_{mode}_s{seed}';path=(B if mode=='current' else P)/f'ep{ep}';e=Env(path/'scene.xml',json.load(open(path/'config.json')));mujoco.mj_setState(e.model,e.data,fork,state_spec);mujoco.mj_forward(e.model,e.data);assert np.array_equal(statevector(e),fork);e.elapsed_steps=0;initchecks.append({'run':stem,'integration_sha256':sha});write('initial_state_checks.json',initchecks)
    for cam in ['top','wrist']:saveim(stem+'_'+cam+'_start.png',e.image(cam))
    predict.seed=seed;predict.reset();requests=[]
    class Capture:
     def reset(self):predict.reset()
     def __call__(self,obs):
      pred=predict(obs)[:,:6];requests.append({'step':e.elapsed_steps,'state':obs['observation.state'].tolist(),'chunk':pred.tolist(),'image_hashes':{k:hashlib.sha256(obs[k].tobytes()).hexdigest() for k in ['observation.images.top','observation.images.wrist']}});return pred
    run=AsyncLiveRollout(e,OfflinePolicyWorker(Capture()),task=2,seconds=nsteps/30,threshold=.2,latency_ms=120);run.last_command=last.copy();run.playing=True;trace=[]
    writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-r','10','-i','-','-c:v','libx264','-preset','veryfast','-crf','23','-pix_fmt','yuv420p','-movflags','+faststart',str(P/(stem+'.mp4'))],stdin=subprocess.PIPE)
    print('START',stem,flush=True)
    try:
     for step in range(nsteps):
      run.tick();assert run.steps==step+1,run.status;rec=sample(e,step,run.last_command);yb,yt,yta=colour_contacts(e,'yellow');rec.update(yellow_bilateral=yb,yellow_touch_finger=yt,yellow_touch_table=yta);trace.append(rec)
      if step%3==0:
       im=np.hstack([e.image('top'),e.image('wrist')]);cv2.putText(im,f'{stem} +{(step+1)/30:.1f}s',(8,25),0,.55,(255,255,0),2);writer.stdin.write(im.tobytes())
      if step%300==299:print('PROGRESS',stem,step+1,flush=True)
     writer.stdin.close();assert writer.wait()==0
    finally:
     if writer.poll() is None:writer.stdin.close();writer.wait()
     e.close()
    write(stem+'_trace.json',trace);write(stem+'_requests.json',requests);write(stem+'_events.json',run.events);res={'episode':ep,'start':start,'condition':mode,'seed':seed,'seconds':nsteps/30,'requests':len(requests),'video':stem+'.mp4',**metrics(trace,init,start)};results.append(res);write('results.json',results);print('RESULT',json.dumps(res),flush=True)
print('DONE',flush=True)
