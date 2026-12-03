import json,subprocess,shutil,hashlib
from pathlib import Path
import numpy as np,cv2,pyarrow.parquet as pq
P=Path('/home/eslab/lerobot/var/sim/real_grip_transition_20261113');P.mkdir(exist_ok=False);D=Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017');G=P.parent/'gripper_pose_isolation_20261113';data=pq.read_table(D/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state','action'],filters=[('episode_index','in',[353,372])]).to_pylist();raw={(r['episode_index'],r['frame_index']):r for r in data};meta={r['episode_index']:r for r in pq.read_table(D/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',[353,372])]).to_pylist()};manifest=[]
def write(n,v):(P/n).write_text(json.dumps(v,indent=2))
for ep,event in [(353,172),(372,209)]:
 start=event-25;end=event+50;n=end-start+1;r=meta[ep];key='videos/observation.images.wrist';path=D/f'videos/observation.images.wrist'/f"chunk-{int(r[key+'/chunk_index']):03d}"/f"file-{int(r[key+'/file_index']):03d}.mp4";ts=float(r[key+'/from_timestamp'])+start/30
 proc=subprocess.run(['ffmpeg','-v','error','-ss',f'{max(ts-1e-6,0):.9f}','-c:v','libdav1d','-i',str(path),'-frames:v',str(n),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'],capture_output=True,check=True);frames=np.frombuffer(proc.stdout,np.uint8).reshape(n,480,640,3).copy();np.savez_compressed(P/f'ep{ep}_frames.npz',frames=frames,start=start,event=event)
 checkframe=210 if ep==353 else 230;prior=cv2.cvtColor(cv2.imread(str(G/f'ep{ep}_f{checkframe}_real_wrist.png')),cv2.COLOR_BGR2RGB);diff=[float(np.abs(frames[checkframe-start+j].astype(float)-prior).mean()) for j in [-1,0,1]];manifest.append({'episode':ep,'event_frame':event,'start':start,'end':end,'source_video':str(path),'start_video_timestamp':ts,'prior_frame_check':checkframe,'prior_frame_mae_offsets_minus1_0_plus1':diff})
 # No image warp: raw sequence plus frame-aligned recorded action/feedback labels.
 writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x520','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','19','-pix_fmt','yuv420p','-movflags','+faststart',str(P/f'ep{ep}_real_transition.mp4')],stdin=subprocess.PIPE)
 for k,im in enumerate(frames):
  f=start+k;row=raw[ep,f];out=np.vstack([im,np.full((40,640,3),245,np.uint8)]);cv2.putText(out,f"ep{ep} f{f} t={(f-event)/30:+.2f}s cmd={row['action'][5]:.2f} feedback={row['observation.state'][5]:.2f}",(6,505),0,.55,(0,0,0),1);writer.stdin.write(out.tobytes())
 writer.stdin.close();assert writer.wait()==0
 for offset in [-15,-5,0,5,15,30,45]:
  im=frames[event+offset-start];cv2.imwrite(str(P/f'ep{ep}_f{event+offset}.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
 rows=[]
 for offset in [-15,-5,0,5,15,30,45]:
  f=event+offset;im=cv2.cvtColor(frames[f-start],cv2.COLOR_RGB2BGR);im=cv2.resize(im,(480,360));cv2.putText(im,f"f{f} {offset/30:+.2f}s cmd{raw[ep,f]['action'][5]:.1f} state{raw[ep,f]['observation.state'][5]:.2f}",(6,24),0,.55,(0,0,0),3);cv2.putText(im,f"f{f} {offset/30:+.2f}s cmd{raw[ep,f]['action'][5]:.1f} state{raw[ep,f]['observation.state'][5]:.2f}",(6,24),0,.55,(255,255,255),1);rows.append(im)
 rows.append(np.zeros_like(rows[0]));cv2.imwrite(str(P/f'ep{ep}_contact_sheet.jpg'),np.vstack([np.hstack(rows[i:i+2]) for i in range(0,8,2)]))
write('manifest.json',manifest);write('recorded_joints.json',[{'episode':ep,'frame':f,**{'state':raw[ep,f]['observation.state'],'action':raw[ep,f]['action']}} for ep,event in [(353,172),(372,209)] for f in range(event-25,event+51)]);(P/'scripts').mkdir();shutil.copy2('/tmp/so101_real_grip_transition.py',P/'scripts/so101_real_grip_transition.py');print(json.dumps(manifest),flush=True)
