import json,subprocess,os
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,cv2
ROOT=Path('/home/eslab/lerobot');OUT=ROOT/'var/custom_goal_pair/real_motion_comparison';DATA=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
masks=json.loads((ROOT/'eslab1234/smolvla_rwfm_general_masked575_topgrasp_755ep_v1/meta/rwfm_learn_segments.json').read_text())['episodes']
old=json.loads(subprocess.check_output(['git','show','71c125aa3:project/config/runtime.json'],cwd=ROOT));keys=['shoulder_pan.pos','shoulder_lift.pos','elbow_flex.pos','wrist_flex.pos','wrist_roll.pos'];hover=np.array([old['poses']['stack_hover'][k] for k in keys]);observe=np.array([old['poses']['observe'][k] for k in keys])
eps={1:np.rint(np.linspace(0,352,10)).astype(int).tolist(),2:np.rint(np.linspace(353,574,10)).astype(int).tolist()};records=[]
for task,episodes in eps.items():
 for ep in episodes:
  raw=sorted(pq.read_table(DATA/'data/chunk-000/file-000.parquet',filters=[('episode_index','=',ep)]).to_pylist(),key=lambda r:r['frame_index']);a=np.array([r['action'] for r in raw]);s=np.array([r['observation.state'] for r in raw]);
  for cycle in masks[str(ep)]['cycles']:
   begin,end,close=cycle['mask_start_frame'],cycle['mask_end_frame'],cycle['close_frame']
   release=next((i for i in range(begin,end-2) if np.all(a[i:i+3,5]>=35) and np.sqrt(np.mean((a[i,:5]-observe)**2))>10),None)
   r=dict(task=task,episode=ep,color=['red','yellow','wood','green','blue'][cycle['cycle_index']-1],close_frame=close,release_frame=release,return_frame=end)
   stop=min(end+60,len(s))
   rd=np.sqrt(np.mean((s[end:stop,:5]-observe)**2,axis=1))
   r['return_frame']=end+int(np.argmin(rd))
   r['return_state_rms_deg']=float(rd.min())
   if release is not None:
    r['close_to_release_s']=(release-close)/30;r['release_to_return_s']=(r['return_frame']-release)/30
    d=np.sqrt(np.mean((a[begin:release+1,:5]-hover)**2,axis=1));h=begin+int(np.argmin(d));r['hover_command_rms_deg']=float(d.min());r['hover_frame']=h
    r['hover_state_rms_deg']=float(np.sqrt(np.mean((s[h,:5]-hover)**2)))
    r['hover_state_deg']=s[h,:5].tolist()
    if task==2 and d.min()<.1:
     dep=next((i for i in range(h+1,release-1) if np.all(np.sqrt(np.mean((a[i:i+3,:5]-hover)**2,axis=1))>.5)),h)
     r['hover_departure_frame']=dep;r['hover_to_release_s']=(release-dep)/30
   records.append(r)
(OUT/'real_cycles.json').write_text(json.dumps(records,indent=2))
summary={}
for t in [1,2]:
 rr=[r for r in records if r['task']==t];stats={}
 for k in ['close_to_release_s','release_to_return_s','hover_to_release_s','hover_command_rms_deg','hover_state_rms_deg','return_state_rms_deg']:
  v=[r[k] for r in rr if k in r]
  if v:stats[k]=dict(n=len(v),median=float(np.median(v)),min=float(min(v)),max=float(max(v)))
 summary[str(t)]=dict(episodes=eps[t],cycles=len(rr),exact_fixed_hover=sum(r.get('hover_command_rms_deg',999)<.1 for r in rr),stats=stats)
print(json.dumps(summary,indent=2));(OUT/'summary.json').write_text(json.dumps(summary,indent=2))
for ep in [0,156,353,451,574]:
 r=next(r for r in records if r['episode']==ep and r['color']=='red')
 frames=[r['close_frame'],r['close_frame']+30,r['hover_frame'] if r['task']==2 else (r['close_frame']+r['release_frame'])//2,r['release_frame'],r['return_frame']]
 cams=[]
 for cam in ['top','wrist']:
  src=ROOT/f'var/sim/full_expert_replay_20261116/ep{ep}_real_{cam}.mp4';dst=OUT/src.name
  if not dst.exists():os.link(src,dst)
  cap=cv2.VideoCapture(str(src));fps=cap.get(cv2.CAP_PROP_FPS);tiles=[]
  for frame in frames:
   cap.set(cv2.CAP_PROP_POS_MSEC,frame/30*1000);ok,img=cap.read();assert ok,(ep,frame)
   img=cv2.resize(img,(320,240));cv2.putText(img,f'EP{ep} {cam} f{frame}',(8,18),0,.5,(0,255,255),1);tiles.append(img)
  cap.release();cams.append(np.concatenate(tiles,axis=1))
 cv2.imwrite(str(OUT/f'ep{ep}_stages.jpg'),np.concatenate(cams,axis=0))
