from common import *
C=Path('var/sim/cumulative_bundle_20261114');cases=json.load(open(P/'cases.json'));results=[];provenance=[]
def video_writer(path):
 return subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-r','10','-i','-','-c:v','libx264','-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(path)],stdin=subprocess.PIPE)
# First produce all recorded clips and physical replays. Do not use outcomes to change layouts.
for case in cases:
 ep=case['episode'];r=meta[ep]
 for cam in ['top','wrist']:
  key='videos/observation.images.'+cam;v=D/f'videos/observation.images.{cam}'/f"chunk-{int(r[key+'/chunk_index']):03d}"/f"file-{int(r[key+'/file_index']):03d}.mp4";ts=max(float(r[key+'/from_timestamp'])-1e-6,0)
  out=P/f'ep{ep}_real_{cam}.mp4'
  subprocess.run(['ffmpeg','-v','error','-y','-ss',f'{ts:.9f}','-c:v','libdav1d','-i',str(v),'-an','-vf',"trim=start_frame=1:end_frame=1051,select='not(mod(n,3))',setpts=N/(10*TB)",'-frames:v','350','-r','10','-c:v','libx264','-preset','veryfast','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(out)],check=True)
  provenance.append({'episode':ep,'camera':cam,'source':str(v),'timestamp':float(r[key+'/from_timestamp']),'frames':'1,4,...1048'});write('provenance.json',provenance)
 for mode,src in [('current',B),('cumulative',C)]:
  e=Env(src/'ep353/scene.xml',json.load(open(src/'ep353/config.json')));e.reset(case['state'],case['blocks']);ini=sample(e,-1,case['state']);trace=[];w=video_writer(P/f'ep{ep}_replay_{mode}.mp4')
  for step in range(1050):
   command=raw[ep][step]['action'];e.step(command);rec=sample(e,step,command);rec['yellow_bilateral']=colour_contacts(e,'yellow')[0];trace.append(rec)
   if step%3==0:w.stdin.write(np.hstack([e.image('top'),e.image('wrist')]).tobytes())
  w.stdin.close();assert w.wait()==0;e.close();res={'episode':ep,'kind':'replay','condition':mode,'seed':None,**metrics(trace,ini,'initial')};results.append(res);write('results.json',results);write(f'ep{ep}_replay_{mode}_trace.json',trace);print('REPLAY',ep,mode,flush=True)
predict=NativePredictor({'parent':str(model_path('865')),'processor':str(model_path('865'))})
for case in cases:
 ep=case['episode']
 for mode,src in [('current',B),('cumulative',C)]:
  e=Env(src/'ep353/scene.xml',json.load(open(src/'ep353/config.json')));e.reset(case['state'],case['blocks']);ini=sample(e,-1,case['state']);predict.seed=1030;predict.reset();requests=[]
  class Capture:
   def reset(self):predict.reset()
   def __call__(self,obs):
    pred=predict(obs)[:,:6];requests.append({'step':e.elapsed_steps,'state':obs['observation.state'].tolist(),'chunk':pred.tolist()});return pred
  run=AsyncLiveRollout(e,OfflinePolicyWorker(Capture()),task=2,seconds=35,threshold=.2,latency_ms=120);run.last_command=np.array(case['state']);run.playing=True;trace=[];stem=f'ep{ep}_initial_{mode}_s1030';w=video_writer(P/(stem+'.mp4'));print('START',stem,flush=True)
  for step in range(1050):
   run.tick();assert run.steps==step+1,run.status;rec=sample(e,step,run.last_command);rec['yellow_bilateral']=colour_contacts(e,'yellow')[0];trace.append(rec)
   if step%3==0:w.stdin.write(np.hstack([e.image('top'),e.image('wrist')]).tobytes())
  w.stdin.close();assert w.wait()==0;e.close();write(stem+'_trace.json',trace);write(stem+'_requests.json',requests);write(stem+'_events.json',run.events);res={'episode':ep,'kind':'model','condition':mode,'seed':1030,**metrics(trace,ini,'initial')};results.append(res);write('results.json',results);print('RESULT',json.dumps(res),flush=True)
print('DONE',flush=True)
