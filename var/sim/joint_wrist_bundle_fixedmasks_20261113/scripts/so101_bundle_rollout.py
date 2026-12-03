import os,json,subprocess,time
from pathlib import Path
import numpy as np,cv2,torch
from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.live_policy import NativePredictor,model_path
from lerobot.grad_project.simulation.async_policy import OfflinePolicyWorker,AsyncLiveRollout
P=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113');B=Path('var/sim/wrist_postgeometry_20261113');cases=json.load(open(P/'cases.json'));profile=json.load(open(P/'wrist_response.json'));torch.set_num_threads(4);y,x=np.mgrid[:480,:640];x=(x-320)/320;y=(y-240)/240;features=np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],-1);gain=np.clip(np.exp(features@np.array(profile['gain_log_polynomial_RGB'])),*profile['gain_clip']);lut=np.array(profile['RGB_LUT'])
class Env(SO101Environment):
 def image(self,camera):
  im=super().image(camera)
  if camera=='wrist' and self.config.get('apply_response',False):
   a=np.clip(im*gain,0,255).astype('uint8');out=np.stack([lut[a[:,:,ch],ch] for ch in range(3)],-1);im=np.clip(cv2.GaussianBlur(out.astype('float32'),(0,0),profile['blur_sigma_px']),0,255).astype('uint8')
  return im
predict=NativePredictor({'parent':str(model_path('865')),'processor':str(model_path('865'))});results=[]
def sustain(v,n=10):
 count=0
 for i,x in enumerate(v):
  count=count+1 if x else 0
  if count>=n:return (i+1)/30
 return None
for ep,f in [(353,326),(372,354)]:
 c=next(c for c in cases if c['episode']==ep and c['frame']==f)
 for mode in ['before','appearance']:
  path=(B if mode=='before' else P)/f'ep{ep}';cfg=json.load(open(path/'config.json'));cfg['apply_response']=mode=='appearance';e=Env(path/'scene.xml',cfg);e.reset(c['state'],c['blocks']);predict.seed=1030;predict.reset();worker=OfflinePolicyWorker(lambda o:predict(o)[:,:6])
  # Worker restart needs reset; provide a small callable wrapper.
  class Predict:
   def reset(self):predict.reset()
   def __call__(self,o):return predict(o)[:,:6]
  run=AsyncLiveRollout(e,OfflinePolicyWorker(Predict()),task=2,seconds=15,threshold=.2,latency_ms=120);run.playing=True;pads=[e.id('geom',n) for n in ['fixed_pad','moving_pad']];start=e.data.geom_xpos[pads].mean(0).copy();trace=[];video=P/f'ep{ep}_{mode}_rollout.mp4';writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-r','10','-i','-','-c:v','libx264','-preset','veryfast','-crf','22','-pix_fmt','yuv420p','-movflags','+faststart',str(video)],stdin=subprocess.PIPE)
  try:
   for step in range(450):
    run.tick();assert run.steps==step+1,run.status;blocks=e.block_positions();tcp=e.data.geom_xpos[pads].mean(0).copy();trace.append({'step':step,'state':e.state().tolist(),'command':run.last_command.tolist(),'tcp':tcp.tolist(),'blocks':{k:v.tolist() for k,v in blocks.items()}})
    if step%3==0:
     im=np.hstack([e.image('top'),e.image('wrist')]);cv2.putText(im,f'ep{ep} {mode} {(step+1)/30:.1f}s',(12,26),0,.7,(255,255,0),2);writer.stdin.write(im.tobytes())
   writer.stdin.close();assert writer.wait()==0
   tcp=np.array([r['tcp'] for r in trace]);red=np.array([r['blocks']['red'] for r in trace]);yellow=np.array([r['blocks']['yellow'] for r in trace]);clear=(tcp[:,2]-start[2]>.08)&(np.linalg.norm(tcp-red,axis=1)>.10);approach=(np.linalg.norm(tcp[:,:2]-yellow[:,:2],axis=1)<.04)&(abs(tcp[:,2]-yellow[:,2])<.06);result={'episode':ep,'start_frame':f,'condition':mode,'seed':1030,'seconds':15,'sustained_red_clearance_s':sustain(clear),'sustained_yellow_approach_s':sustain(approach),'max_tcp_rise_cm':float((tcp[:,2]-start[2]).max()*100),'final_red_xyz':red[-1].tolist(),'video':video.name,'requests':run.request_count};results.append(result);(P/f'ep{ep}_{mode}_rollout_trace.json').write_text(json.dumps(trace));(P/'rollout_results.json').write_text(json.dumps(results,indent=2));print(json.dumps(result),flush=True)
  finally:
   if writer.poll() is None:writer.stdin.close();writer.wait()
   e.close()
(P/'rollout_protocol.json').write_text(json.dumps({'method':'2post-release starts x2conditions x1noise seed,15s continuous physics,865Task2,50chunk latestonly,remainingthreshold.2,assumed120ms response. No GT after reset/no returnFSM/no attach.','caveat':'Small pilot,not statistical success rate;historical manually reconstructed blockstates,not full5blockevaluation. Clearance is proxy,not exact observe-pose achievement.'},indent=2));print('DONE')
