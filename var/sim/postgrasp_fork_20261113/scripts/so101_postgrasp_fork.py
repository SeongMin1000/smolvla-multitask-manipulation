import os,json,time,copy,hashlib,subprocess
from pathlib import Path
import numpy as np,cv2,torch,mujoco,pyarrow.parquet as pq
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.live_policy import NativePredictor,model_path,PROMPTS
from lerobot.grad_project.simulation.async_policy import OfflinePolicyWorker,AsyncLiveRollout
os.chdir('/home/eslab/lerobot');P=Path('var/sim/postgrasp_fork_20261113');P.mkdir(exist_ok=False);B=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');cases=json.load(open(B/'cases.json'));profile=json.load(open(B/'wrist_response.json'));data=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[353,372])]).to_pylist();raw={ep:sorted([r for r in data if r['episode_index']==ep],key=lambda r:r['frame_index']) for ep in [353,372]};metas=pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',[353,372])]).to_pylist();meta={r['episode_index']:r for r in metas};torch.set_num_threads(4);yy,xx=np.mgrid[:480,:640];xx=(xx-320)/320;yy=(yy-240)/240;feat=np.stack([np.ones_like(xx),xx,yy,xx*xx,xx*yy,yy*yy],-1);gain=np.clip(np.exp(feat@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);lut=np.array(profile['RGB_LUT']);state_spec=mujoco.mjtState.mjSTATE_INTEGRATION

def write(n,x):(P/n).write_text(json.dumps(x,indent=2))
def saveim(name,im):cv2.imwrite(str(P/name),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
def actual(ep,fr,cam):
 r=meta[ep];key='videos/observation.images.'+cam;v=D/f'videos/observation.images.{cam}'/f"chunk-{int(r[key+'/chunk_index']):03d}"/f"file-{int(r[key+'/file_index']):03d}.mp4";ts=float(r[key+'/from_timestamp'])+fr/30;proc=subprocess.run(['ffmpeg','-v','error','-ss',str(ts),'-c:v','libdav1d','-i',str(v),'-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True);im=np.frombuffer(proc.stdout,np.uint8).reshape(480,640,3).copy();saveim(f'ep{ep}_f{fr}_real_{cam}.png',im);return im
class Env(SO101Environment):
 def image(self,cam):
  im=super().image(cam)
  if cam=='wrist':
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
write('protocol.json',{'model':str(model_path('865')),'prompt':PROMPTS[1],'frozen_scene':str(B),'task':'Task2 RED centerplacement,not Task1 slots orfive-blocksuccess','fork':'Natural action replay from initial scene until bilateralredgrasp+redcenter>35mm for10consecutive30Hzsteps. Clone complete MuJoCo INTEGRATION state;no attach/resetafterfork.','conditions':'expert actions vs865async latestonly50 remainingthreshold.2 assumed120ms. Both first4ticks hold previous action (maintainclosingforce),thenexpertcontinuesrecordedactions;modeldropsstalechunkindex0 perexistingqueue. Same20s budget.','seeds':[1030],'metrics':'Goalcenter(.2696353,-.0052686);stable release=redtablecontact,no fingercontact,zcenter<15mm anddisplacement<.5mm/frame for15frames;firstsustained20mmTCP trajectory difference5frames,not automaticallyfailure. Release andreturn examinedseparately.','limits':'Two historical scenes,1seed,simstatefromreplaynotexactrealstate. Pixel,physics,calibration uncertainty remains. No fitting orretuningduringcomparison.'})
predict=NativePredictor({'parent':str(model_path('865')),'processor':str(model_path('865'))});allres=[];forks=[];probe=[]
for ep in [353,372]:
 path=B/f'ep{ep}';cfg=json.load(open(path/'config.json'));ini=next(c for c in cases if c['episode']==ep and c['stage']=='initial');warm=Env(path/'scene.xml',cfg);warm.reset(ini['state'],ini['blocks']);streak=0
 for f in range(260):
  warm.step(raw[ep][f]['action']);both,_,_=contacts(warm);p=warm.block_positions()['red'];streak=streak+1 if both and p[2]>.035 else 0
  if streak>=10:break
 else:raise RuntimeError(f'No stable natural grasp ep{ep}')
 fork=statevector(warm);forkstate=warm.state().copy();last=np.array(raw[ep][f]['action']);forks.append({'episode':ep,'after_recorded_action_frame':f,'next_reference_frame':f+1,'native_state':forkstate.tolist(),'recorded_state_next':raw[ep][f+1]['observation.state'],'state_error_first5_deg':float(np.abs(forkstate[:5]-np.array(raw[ep][f+1]['observation.state'])[:5]).mean()),'red_xyz':warm.block_positions()['red'].tolist(),'both_fingers_contact':contacts(warm)[0],'state_sha256':hashlib.sha256(fork.tobytes()).hexdigest(),'holding_command':last.tolist()});np.savez_compressed(P/f'ep{ep}_fork.npz',integration_state=fork,native_state=forkstate,holding_command=last,after_frame=f);write('forks.json',forks)
 realobs={'observation.images.'+cam:actual(ep,f+1,cam) for cam in ['top','wrist']};simobs=warm.observation(PROMPTS[1])
 for cam in ['top','wrist']:saveim(f'ep{ep}_fork_sim_{cam}.png',simobs['observation.images.'+cam])
 gt=np.stack([r['action'] for r in raw[ep][f+1:f+51]])
 for statekind in ['sim','real']:
  for imagekind in ['sim','real']:
   obs=copy.deepcopy(simobs);obs['observation.state']=forkstate.copy() if statekind=='sim' else np.array(raw[ep][f+1]['observation.state'],np.float32)
   if imagekind=='real':obs.update(realobs)
   predict.seed=1030;predict.reset();pred=predict(obs)[:,:6];np.savez_compressed(P/f'ep{ep}_forkprobe_{statekind}state_{imagekind}images.npz',pred=pred,gt=gt,state=obs['observation.state']);probe.append({'episode':ep,'state':statekind,'images':imagekind,'mae_first5_deg':float(np.abs(pred[:,:5]-gt[:,:5]).mean()),'gripper_mae_native':float(np.abs(pred[:,5]-gt[:,5]).mean())})
 write('fork_input_probe.json',probe);warm.close();traces={};requests={};init_hash=[]
 for mode in ['expert','model']:
  e=Env(path/'scene.xml',cfg);mujoco.mj_setState(e.model,e.data,fork,state_spec);mujoco.mj_forward(e.model,e.data);assert np.array_equal(statevector(e),fork);init_hash.append(hashlib.sha256(statevector(e).tobytes()).hexdigest());e.elapsed_steps=0;trace=[];recorded_requests=[];predict.seed=1030;predict.reset()
  class Capture:
   def reset(self):predict.reset()
   def __call__(self,obs):
    pred=predict(obs)[:,:6];idx=len(recorded_requests);recorded_requests.append({'step':e.elapsed_steps,'state':obs['observation.state'].tolist(),'chunk':pred.tolist()})
    for cam in ['top','wrist']:saveim(f'ep{ep}_request{idx}_{cam}.png',obs['observation.images.'+cam])
    return pred
  run=AsyncLiveRollout(e,OfflinePolicyWorker(Capture()),task=2,seconds=20,threshold=.2,latency_ms=120);run.last_command=last.copy();run.playing=True;writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-r','10','-i','-','-c:v','libx264','-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(P/f'ep{ep}_{mode}.mp4')],stdin=subprocess.PIPE)
  try:
   for step in range(600):
    if mode=='model':run.tick();assert run.steps==step+1,run.status;cmd=run.last_command
    else:cmd=last if step<4 else np.array(raw[ep][f+1+step-4]['action']);e.step(cmd)
    rec=sample(e,step,cmd);trace.append(rec)
    if step%3==0:
     im=np.hstack([e.image('top'),e.image('wrist')]);cv2.putText(im,f'ep{ep} {mode} +{(step+1)/30:.1f}s',(8,25),0,.7,(255,255,0),2);writer.stdin.write(im.tobytes())
   writer.stdin.close();assert writer.wait()==0
   traces[mode]=trace;requests[mode]=recorded_requests;write(f'ep{ep}_{mode}_trace.json',trace)
   if mode=='model':write(f'ep{ep}_requests.json',recorded_requests);write(f'ep{ep}_events.json',run.events)
   red=np.array([r['blocks']['red'] for r in trace]);goal=np.array([.269635287782,-.005268642602]);xy=np.linalg.norm(red[:,:2]-goal,axis=1);motion=np.r_[0,np.linalg.norm(np.diff(red,axis=0),axis=1)];placed=np.array([r['red_touch_table'] and not r['red_touch_finger'] for r in trace])&(red[:,2]<.015)&(motion<.0005);release=sustained(placed,15);openidx=next((i for i,r in enumerate(trace) if r['command'][5]>=35),None);hover=sustained((xy<.025)&(red[:,2]>.08)&np.array([r['red_bilateral'] for r in trace]),5);tcp=np.array([r['tcp'] for r in trace]);ret=None
   if release is not None:ri=sustained((tcp[release:,2]-tcp[release,2]>.08)&(np.linalg.norm(tcp[release:]-red[release:],axis=1)>.10),10);ret=release+ri if ri is not None else None
   result={'episode':ep,'condition':mode,'fork_after_frame':f,'hover_over_goal_s':None if hover is None else (hover+1)/30,'first_open_command_s':None if openidx is None else (openidx+1)/30,'red_xy_error_at_open_mm':None if openidx is None else float(xy[openidx]*1000),'red_height_at_open_mm':None if openidx is None else float(red[openidx,2]*1000),'stable_release_s':None if release is None else (release+1)/30,'released_xy_error_mm':None if release is None else float(xy[release]*1000),'return_clearance_s':None if ret is None else (ret+1)/30,'final_red_xy_error_mm':float(xy[-1]*1000),'min_held_red_goal_xy_mm':float(np.min(xy[np.array([r['red_bilateral'] for r in trace])])*1000) if any(r['red_bilateral'] for r in trace) else None,'model_requests':len(recorded_requests),'video':f'ep{ep}_{mode}.mp4'};allres.append(result);write('results.json',allres);print(json.dumps(result),flush=True)
  finally:
   if writer.poll() is None:writer.stdin.close();writer.wait()
   e.close()
 assert len(set(init_hash))==1
 a,b=traces['expert'],traces['model'];tcpdiff=np.linalg.norm(np.array([r['tcp'] for r in a])-np.array([r['tcp'] for r in b]),axis=1)*1000;cdiff=np.array([r['command'] for r in b])-np.array([r['command'] for r in a]);idx=sustained(tcpdiff>20,5);firstreq=requests['model'][0];diag={'episode':ep,'same_initial_integration_state':True,'first_sustained_TCP_difference_gt20mm_s':None if idx is None else (idx+1)/30,'first_second_command_MAE_first5_deg':np.abs(cdiff[4:34,:5]).mean(0).tolist(),'first_second_TCP_distance_mean_mm':float(tcpdiff[4:34].mean()),'first_second_TCP_distance_max_mm':float(tcpdiff[4:34].max()),'command_MAE_first5_deg_first50_received':float(np.abs(np.array(firstreq['chunk'])[:,:5]-gt[:,:5]).mean()),'note':'Early trajectory difference detects divergence,not uniquely error;alternative valid paths possible. Finalgoal and release assessedseparately.'};write(f'ep{ep}_divergence.json',diag);print('DIVERGENCE',json.dumps(diag),flush=True)
write('file_hashes.json',{str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in [B/'wrist_response.json',*[B/f'ep{ep}'/name for ep in [353,372] for name in ['scene.xml','config.json']]]});print('DONE',flush=True)
