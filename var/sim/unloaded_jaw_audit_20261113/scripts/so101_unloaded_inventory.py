import json,subprocess
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,cv2
P=Path('var/sim/unloaded_jaw_audit_20261113');P.mkdir(exist_ok=False);D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');eps=[0,20,48,353,372,400]
raw=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','action','observation.state'],filters=[('episode_index','in',eps)]).to_pylist();meta={r['episode_index']:r for r in pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',eps)]).to_pylist()};summary=[];candidates=[]
for ep in eps:
 rows=[r for r in raw if r['episode_index']==ep];rows.sort(key=lambda r:r['frame_index']);states=np.array([r['observation.state'] for r in rows]);actions=np.array([r['action'] for r in rows]);q=states[:,5];dq=np.r_[0,np.diff(q)];selected={0}
 # Candidate frames across native opening, close following target; not yet unloaded classified.
 for target in [0,10,20,28,35,40,45]:
  eligible=np.where((abs(q-target)<2)&(abs(actions[:,5]-q)<3))[0]
  if len(eligible):selected.add(int(eligible[np.argmin(abs(q[eligible]-target))]))
 # Around first red release, plus return and pre-grasp approach for current episodes.
 if ep==353:selected.update([90,105,115,320,323,326,329,332,340,365,390])
 if ep==372:selected.update([120,135,145,348,351,354,357,360,370,390,415])
 summary.append({'episode':ep,'n':len(q),'state_minmax':[float(q.min()),float(q.max())],'frames_state_lt5':int((q<5).sum()),'selected':sorted(selected)})
 tiles=[]
 for f in sorted(selected):
  r=rows[f];key='videos/observation.images.wrist';m=meta[ep];path=D/key/f"chunk-{int(m[key+'/chunk_index']):03d}"/f"file-{int(m[key+'/file_index']):03d}.mp4";ts=float(m[key+'/from_timestamp'])+f/30
  proc=subprocess.run(['ffmpeg','-v','error','-ss',f'{max(ts-1e-6,0):.9f}','-c:v','libdav1d','-i',str(path),'-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True);im=np.frombuffer(proc.stdout,np.uint8).reshape(480,640,3);cv2.imwrite(str(P/f'ep{ep}_f{f}_real.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR));rec={'episode':ep,'frame':f,'state':r['observation.state'],'action':r['action']};candidates.append(rec)
  tile=cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2BGR),(320,240));tile=np.vstack([np.full((28,320,3),245,np.uint8),tile]);cv2.putText(tile,f'{ep}:{f} state{q[f]:.2f} cmd{actions[f,5]:.2f}',(4,20),0,.47,(0,0,0),1);tiles.append(tile)
 while len(tiles)%3:tiles.append(np.zeros_like(tiles[0]))
 cv2.imwrite(str(P/f'ep{ep}_sheet.jpg'),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]));print(summary[-1],flush=True)
(P/'inventory.json').write_text(json.dumps(summary,indent=2));(P/'cases.json').write_text(json.dumps(candidates,indent=2))
