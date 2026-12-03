import json,subprocess,shutil
from pathlib import Path
import numpy as np,cv2,pyarrow.parquet as pq
P=Path('var/sim/loaded_top_audit_20261113');D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');seg=json.loads((P.parent/'gripper_mapping_audit_20261113/real_segments.json').read_text());meta={r['episode_index']:r for r in pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',sorted(set(r['episode'] for r in seg)))]).to_pylist()};tiles=[]
for s in seg:
 ep=s['episode'];event=s['strong_end'];pair=[]
 for off in [-5,15]:
  f=event+off;m=meta[ep];key='videos/observation.images.top';path=D/key/f"chunk-{int(m[key+'/chunk_index']):03d}"/f"file-{int(m[key+'/file_index']):03d}.mp4";ts=float(m[key+'/from_timestamp'])+f/30;p=subprocess.run(['ffmpeg','-v','error','-ss',f'{max(ts-1e-6,0):.9f}','-c:v','libdav1d','-i',str(path),'-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True);im=np.frombuffer(p.stdout,np.uint8).reshape(480,640,3);cv2.imwrite(str(P/f'screen_ep{ep}_f{f}.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR));im=cv2.resize(cv2.cvtColor(im,cv2.COLOR_RGB2BGR),(480,360));im=np.vstack([np.full((25,480,3),245,np.uint8),im]);cv2.putText(im,f'ep{ep} f{f} event{event} offset{off:+}',(5,19),0,.5,(0,0,0),1);pair.append(im)
 tiles.append(np.hstack(pair));print(ep,event,flush=True)
for k in range(0,len(tiles),5):cv2.imwrite(str(P/f'top_screen_{k//5}.jpg'),np.vstack(tiles[k:k+5]))
shutil.copy2(__file__,P/'scripts'/Path(__file__).name)
