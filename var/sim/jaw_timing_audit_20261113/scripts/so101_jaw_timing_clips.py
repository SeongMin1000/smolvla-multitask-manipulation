import json,subprocess,shutil
from pathlib import Path
import numpy as np,pyarrow.parquet as pq,cv2
P=Path('var/sim/jaw_timing_audit_20261113');D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');z=np.load(P/'jaw_timeseries.npz');eligible=[]
for ep in np.unique(z['episode']):
 ii=np.where(z['episode']==ep)[0];ii=ii[np.argsort(z['frame'][ii])];q=z['state'][ii]
 if 15<q[0]<30 and q[:80].max()>40 and q[-1]<5:eligible.append(int(ep))
eps=[eligible[i] for i in np.linspace(0,len(eligible)-1,min(6,len(eligible)),dtype=int)];print('eligible',len(eligible),'selected',eps,flush=True)
meta={r['episode_index']:r for r in pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',eps)]).to_pylist()};info=[]
for ep in eps:
 ii=np.where(z['episode']==ep)[0];ii=ii[np.argsort(z['frame'][ii])];q=z['state'][ii];action=z['action'][ii];n=len(ii);r=meta[ep];key='videos/observation.images.wrist';path=D/key/f"chunk-{int(r[key+'/chunk_index']):03d}"/f"file-{int(r[key+'/file_index']):03d}.mp4";tiles=[]
 for stage,start,count in [('opening',0,70),('closing',n-70,70)]:
  ts=float(r[key+'/from_timestamp'])+start/30;p=subprocess.run(['ffmpeg','-v','error','-ss',f'{max(ts-1e-6,0):.9f}','-c:v','libdav1d','-i',str(path),'-frames:v',str(count),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True);frames=np.frombuffer(p.stdout,np.uint8).reshape(count,480,640,3).copy();np.savez_compressed(P/f'ep{ep}_{stage}.npz',frames=frames,start=start,state=q[start:start+count],action=action[start:start+count]);selected=[]
  for target in [27,28,29,30,32,35]:selected.append(int(start+np.argmin(abs(q[start:start+count]-target))))
  for f in selected:
   im=cv2.resize(cv2.cvtColor(frames[f-start],cv2.COLOR_RGB2BGR),(320,240));im=np.vstack([np.full((25,320,3),245,np.uint8),im]);cv2.putText(im,f'{ep} {stage} f{f} q{q[f]:.2f}',(4,19),0,.48,(0,0,0),1);tiles.append(im)
  info.append({'episode':ep,'stage':stage,'start':start,'count':count,'selection_frames':selected,'video':str(path),'video_start_timestamp':ts})
 cv2.imwrite(str(P/f'ep{ep}_review.jpg'),np.vstack([np.hstack(tiles[i:i+3]) for i in range(0,len(tiles),3)]));print(ep,flush=True)
(P/'clips.json').write_text(json.dumps(info,indent=2));(P/'scripts').mkdir(exist_ok=True)
for name in ['/tmp/so101_jaw_timing_search.py',__file__]:shutil.copy2(name,P/'scripts'/Path(name).name)
