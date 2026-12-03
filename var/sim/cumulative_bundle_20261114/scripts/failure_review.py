import json,subprocess
from pathlib import Path
import numpy as np,cv2
P=Path('var/sim/cumulative_bundle_20261114');res=json.loads((P/'results.json').read_text());review=[]
for r in res:
 if r['start']!='initial':continue
 t=json.loads((P/(Path(r['video']).stem+'_trace.json')).read_text());first=None;streak=0
 for i,x in enumerate(t):
  if r['red_grasp_s'] is None or x['time_s']<=r['red_grasp_s']:continue
  red=np.array(x['blocks']['red']);outside=abs(red[0]-.269635287782)>=.05 or abs(red[1]+.005268642602)>=.10
  ok=x['red_touch_table'] and not x['red_touch_finger'] and red[2]<.015 and outside
  streak=streak+1 if ok else 0
  if streak>=15:first=i-14;break
 review.append({'episode':r['episode'],'condition':r['condition'],'seed':r['seed'],'outside_goal_floor_after_grasp_s':None if first is None else t[first]['time_s'],'jaw_command_at_outside_floor':None if first is None else t[first]['command'][5],'jaw_state_at_outside_floor':None if first is None else t[first]['state'][5],'note':'Outside-goal floor state does not by itself distinguish commanded opening versus slipping. Gripper native units0..100.'})
rows=[]
for r in res:
 if r['start']!='initial':continue
 ims=[]
 for tm in [0,7,14,21,34]:
  data=subprocess.check_output(['ffmpeg','-v','error','-ss',str(tm),'-i',str(P/r['video']),'-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1']);im=np.frombuffer(data,np.uint8).reshape(480,1280,3)[:,:640];im=cv2.resize(im,(320,240));cv2.putText(im,f'{r["episode"]} {r["condition"]} s{r["seed"]} {tm}s',(3,230),0,.42,(255,255,0),1);ims.append(im)
 rows.append(np.hstack(ims))
cv2.imwrite(str(P/'initial_all_contactsheet.jpg'),cv2.cvtColor(np.vstack(rows),cv2.COLOR_RGB2BGR));(P/'failure_review.json').write_text(json.dumps(review,indent=2));print(json.dumps(review,indent=2))
