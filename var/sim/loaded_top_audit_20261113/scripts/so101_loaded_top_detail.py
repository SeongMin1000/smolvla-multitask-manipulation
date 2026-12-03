import json,subprocess,shutil
from pathlib import Path
import numpy as np,cv2,pyarrow.parquet as pq
P=Path('var/sim/loaded_top_audit_20261113');D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');eps=[20,400];meta={r['episode_index']:r for r in pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',eps)]).to_pylist()};raw={(r['episode_index'],r['frame_index']):r for r in pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',eps)]).to_pylist()};manifest=[]
for ep,event,box in [(20,489,(270,180,390,330)),(400,541,(330,250,470,430))]:
 start=event-15;n=46;views={};m=meta[ep]
 for cam in ['top','wrist']:
  key='videos/observation.images.'+cam;path=D/key/f"chunk-{int(m[key+'/chunk_index']):03d}"/f"file-{int(m[key+'/file_index']):03d}.mp4";ts=float(m[key+'/from_timestamp'])+start/30;p=subprocess.run(['ffmpeg','-v','error','-ss',f'{max(ts-1e-6,0):.9f}','-c:v','libdav1d','-i',str(path),'-frames:v',str(n),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True);views[cam]=np.frombuffer(p.stdout,np.uint8).reshape(n,480,640,3).copy();manifest.append({'episode':ep,'camera':cam,'event':event,'start':start,'frames':n,'source':str(path),'video_start_seconds':ts});np.savez_compressed(P/f'detail_ep{ep}_{cam}.npz',frames=views[cam],start=start)
 for off in [-5,15]:
  f=event+off;cv2.imwrite(str(P/f'ep{ep}_f{f}_wrist.png'),cv2.cvtColor(views['wrist'][f-start],cv2.COLOR_RGB2BGR))
 writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x520','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(P/f'ep{ep}_detail.mp4')],stdin=subprocess.PIPE)
 x0,y0,x1,y1=box
 for k in range(n):
  f=start+k;crop=views['top'][k,y0:y1,x0:x1];scale=min(640/crop.shape[1],480/crop.shape[0]);small=cv2.resize(crop,(round(crop.shape[1]*scale),round(crop.shape[0]*scale)),interpolation=cv2.INTER_NEAREST);left=np.full((480,640,3),30,np.uint8);offset=(640-small.shape[1])//2;left[:small.shape[0],offset:offset+small.shape[1]]=small;out=np.vstack([np.hstack([left,views['wrist'][k]]),np.full((40,1280,3),245,np.uint8)]);r=raw[ep,f];cv2.putText(out,f'ep{ep} f{f} t={(f-event)/30:+.2f}s cmd={r["action"][5]:.2f} state={r["observation.state"][5]:.2f} | Top crop (nearest-neighbor) / Wrist',(5,506),0,.55,(0,0,0),1);writer.stdin.write(out.tobytes())
 writer.stdin.close();assert writer.wait()==0
(P/'detail_manifest.json').write_text(json.dumps(manifest,indent=2));shutil.copy2(__file__,P/'scripts'/Path(__file__).name)
