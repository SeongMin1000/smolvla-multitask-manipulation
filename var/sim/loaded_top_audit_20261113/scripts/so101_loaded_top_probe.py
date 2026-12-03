import json,subprocess,shutil
from pathlib import Path
import numpy as np,cv2,pyarrow.parquet as pq
P=Path('var/sim/loaded_top_audit_20261113');P.mkdir(exist_ok=False);D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');W=P.parent/'real_grip_transition_20261113';meta={r['episode_index']:r for r in pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',[353,372])]).to_pylist()};raw={(r['episode'],r['frame']):r for r in json.loads((W/'recorded_joints.json').read_text())};manifest=[]
for ep,event in [(353,172),(372,209)]:
 start=event-25;n=76;m=meta[ep];key='videos/observation.images.top';path=D/key/f"chunk-{int(m[key+'/chunk_index']):03d}"/f"file-{int(m[key+'/file_index']):03d}.mp4";ts=float(m[key+'/from_timestamp'])+start/30;p=subprocess.run(['ffmpeg','-v','error','-ss',f'{max(ts-1e-6,0):.9f}','-c:v','libdav1d','-i',str(path),'-frames:v',str(n),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True);frames=np.frombuffer(p.stdout,np.uint8).reshape(n,480,640,3).copy();w=np.load(W/f'ep{ep}_frames.npz')['frames'];np.savez_compressed(P/f'ep{ep}_top.npz',frames=frames,start=start,event=event)
 fcheck=210 if ep==353 else 230;prior=cv2.cvtColor(cv2.imread(str(P.parent/f'gripper_pose_isolation_20261113/ep{ep}_f{fcheck}_real_top.png')),cv2.COLOR_BGR2RGB);errors=[float(np.abs(frames[fcheck-start+j].astype(float)-prior).mean()) for j in [-1,0,1]];manifest.append({'episode':ep,'event':event,'start':start,'n':n,'video':str(path),'video_start_seconds':ts,'prior_frame_check':fcheck,'neighbor_check_mae':errors})
 tiles=[]
 for off in [-15,-5,0,5,15,30,45]:
  f=event+off;im=cv2.cvtColor(frames[f-start],cv2.COLOR_RGB2BGR);cv2.imwrite(str(P/f'ep{ep}_f{f}_top.png'),im);tile=cv2.resize(im,(480,360));tile=np.vstack([np.full((28,480,3),245,np.uint8),tile]);cv2.putText(tile,f'ep{ep} f{f} q{raw[ep,f]["state"][5]:.2f} cmd{raw[ep,f]["action"][5]:.2f}',(4,20),0,.55,(0,0,0),1);tiles.append(tile)
 tiles.append(np.zeros_like(tiles[0]));cv2.imwrite(str(P/f'ep{ep}_top_sheet.jpg'),np.vstack([np.hstack(tiles[i:i+2]) for i in range(0,8,2)]))
 writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1280x520','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(P/f'ep{ep}_top_wrist.mp4')],stdin=subprocess.PIPE)
 for k,(top,wrist) in enumerate(zip(frames,w)):
  f=start+k;out=np.vstack([np.hstack([top,wrist]),np.full((40,1280,3),245,np.uint8)]);cv2.putText(out,f'ep{ep} f{f} t={(f-event)/30:+.2f}s command={raw[ep,f]["action"][5]:.2f} feedback={raw[ep,f]["state"][5]:.2f} | Top / Wrist (same dataset index)',(5,506),0,.6,(0,0,0),1);writer.stdin.write(out.tobytes())
 writer.stdin.close();assert writer.wait()==0;print(ep,errors,flush=True)
(P/'manifest.json').write_text(json.dumps(manifest,indent=2));(P/'scripts').mkdir();shutil.copy2(__file__,P/'scripts'/Path(__file__).name)
