"""Review real original575 grasps, without simulation FK or policy inference."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import subprocess

import cv2
import numpy as np
import pyarrow.parquet as pq

DATA = Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
EPISODES = [0,176,352,353,464,574]
COLORS = ['red','yellow','wood','green','blue']


def source(meta,camera):
    key='videos/observation.images.'+camera
    return DATA/key/f"chunk-{int(meta[key+'/chunk_index']):03d}"/f"file-{int(meta[key+'/file_index']):03d}.mp4",float(meta[key+'/from_timestamp'])


def export(case,meta,out):
    prefix=f"ep{case['episode']}_{case['color']}"
    inputs=[]
    for camera in ['top','wrist']:
        path,ts=source(meta,camera)
        inputs+=['-ss',f"{ts+case['clip_start_frame']/30:.9f}",'-threads','1','-c:v','libdav1d','-i',str(path)]
    subprocess.run(['ffmpeg','-v','error',*inputs,'-filter_complex_threads','1','-filter_complex',
                    '[0:v]setpts=PTS-STARTPTS[t];[1:v]setpts=PTS-STARTPTS[w];[t][w]hstack=inputs=2[v]',
                    '-map','[v]','-an','-frames:v',str(case['clip_end_frame']-case['clip_start_frame']),
                    '-r','30','-c:v','libx264','-threads','1','-preset','fast','-crf','21','-pix_fmt','yuv420p',
                    '-movflags','+faststart',str(out/(prefix+'.mp4'))],check=True)
    # Inspect four times in the clip; state values remain tied to their original frame indices.
    cap=cv2.VideoCapture(str(out/(prefix+'.mp4')))
    cells=[]
    for stage,frame in case['review_frames'].items():
        cap.set(cv2.CAP_PROP_POS_FRAMES,frame-case['clip_start_frame'])
        ok,im=cap.read()
        if not ok:raise RuntimeError(f'Failed clip frame {prefix}/{frame}')
        im=cv2.resize(im,(640,240))
        cv2.putText(im,f'{stage} f{frame}',(8,20),0,.5,(0,255,255),1,cv2.LINE_AA)
        cells.append(im)
    cap.release()
    cv2.imwrite(str(out/(prefix+'.jpg')),np.vstack(cells))
    print(prefix,'exported',flush=True)
    return prefix


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args();out=args.output;out.mkdir(parents=True,exist_ok=False)
    metas={r['episode_index']:r for r in pq.read_table(DATA/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',EPISODES)]).to_pylist()}
    cases=[]
    for ep in EPISODES:
        rows=sorted(pq.read_table(DATA/'data/chunk-000/file-000.parquet',columns=['frame_index','action','observation.state'],filters=[('episode_index','=',ep)]).to_pylist(),key=lambda r:r['frame_index'])
        a=np.array([r['action'] for r in rows]);s=np.array([r['observation.state'] for r in rows])
        edges=np.flatnonzero(np.diff(np.r_[False,a[:,-1]<10,False]))
        spans=[(int(i),int(j)) for i,j in zip(edges[::2],edges[1::2],strict=True) if j-i>8 and np.median(s[i:j,-1])>10]
        if len(spans)!=5:raise ValueError(f'Expected five held closures for ep{ep}: {spans}')
        assert all(r['frame_index']==i for i,r in enumerate(rows))
        for color,(i,j) in zip(COLORS,spans,strict=True):
            review={label:min(max(i+delta,0),len(rows)-1) for label,delta in [('approach',-20),('closing',-6),('closed',5),('after',25)]}
            case=dict(episode=ep,task=1 if ep<353 else 2,color=color,close_command_frame=i,closed_span_end=j,
                      clip_start_frame=max(i-60,0),clip_end_frame=min(i+60,len(rows)),review_frames=review,
                      source_task=metas[ep]['tasks'],recorded_values={label:dict(frame=f,action=a[f].tolist(),state=s[f].tolist()) for label,f in review.items()},
                      held_gripper_state_median=float(np.median(s[i:j,-1])),close_action=a[i].tolist(),close_state=s[i].tolist())
            cases.append(case)
    with ThreadPoolExecutor(max_workers=3) as pool:
        futures=[pool.submit(export,c,metas[c['episode']],out) for c in cases]
        for f in futures:f.result()
    for ep in EPISODES:
        images=[cv2.imread(str(out/f'ep{ep}_{c}.jpg')) for c in COLORS]
        cv2.imwrite(str(out/f'ep{ep}_all.jpg'),np.hstack(images))
    # A compact 30-grasp sheet: one actual Top/Wrist pair immediately after close.
    thumbs=[]
    for case in cases:
        strip=cv2.imread(str(out/f"ep{case['episode']}_{case['color']}.jpg"))[480:720]
        cv2.putText(strip,f"EP{case['episode']} {case['color']}",(8,44),0,.6,(0,255,255),1,cv2.LINE_AA)
        thumbs.append(strip)
    cv2.imwrite(str(out/'all_closed.jpg'),np.vstack([np.hstack(thumbs[k:k+5]) for k in range(0,30,5)]))
    report=dict(dataset='eslab1234/multitask_5blocks_v3_575ep_merged',local_source=str(DATA),
                local_source_note='Original575 episode prefix preserved in original865 merged cache; use only ep0..574, exclude HIL/additional placement.',
                selection='Task1 first/middle/last 0,176,352; Task2 first/middle/last353,464,574; all5 colors; chosen before image inspection',
                event='action gripper<10 for>8frames and median follower gripper>10; five spans/episode',
                frame_note='Clip seek uses stored video start timestamp + frame/30; snapshot from transcoded clip. No independent sub-frame synchronization calibration.',
                joint_names=['shoulder_pan','shoulder_lift','elbow_flex','wrist_flex','wrist_roll','gripper'],
                angle_caveat='Motor values are NOT table-relative gripper pitch; no unvalidated CAD mapping used to claim physical tilt degrees.',cases=cases)
    (out/'report.json').write_text(json.dumps(report,indent=2)+'\n')
    options=''.join(f'<option value="ep{c["episode"]}_{c["color"]}">Task{c["task"]} EP{c["episode"]} {c["color"]}</option>' for c in cases)
    (out/'index.html').write_text('''<!doctype html><meta charset="utf-8"><title>575 실제 파지 검토</title>
<style>body{background:#132032;color:#edf4ff;font:16px system-ui;max-width:1280px;margin:20px auto;padding:15px}video{width:100%}img{max-width:100%}select,button{padding:10px}a{color:#8cf}p{line-height:1.6}</style>
<h1>575 데이터셋: 실제 파지 30장면</h1><p>Task1 EP0·176·352 / Task2 EP353·464·574 × 5색. 시뮬이나 모델 예측이 아닌 실제 시연 영상입니다. 왼쪽 Top, 오른쪽 손목.</p>
<select id="case">OPTIONS</select><select id="speed"><option value="1">1배속</option><option value="0.5">0.5배속</option><option value="0.25">0.25배속</option></select>
<video id="video" src="ep0_red.mp4" controls loop></video><p>접근 → 닫는 중 → 닫힘 → 직후 (4장면)</p><img id="stills" src="ep0_red.jpg">
<p>닫기 명령과 실제 집게 상태는 다릅니다. 관절값은 모터 좌표이며, 그 값을 곧바로 바닥 대비 집게 기울기로 해석하지 않습니다.</p>
<p><a href="all_closed.jpg">전체 30파지 이미지 원본</a> · <a href="report.json">프레임·관절값·출처</a></p>
<script>const v=document.getElementById('video');document.getElementById('case').onchange=e=>{v.src=e.target.value+'.mp4';document.getElementById('stills').src=e.target.value+'.jpg';v.load()};document.getElementById('speed').onchange=e=>v.playbackRate=Number(e.target.value);document.querySelectorAll('video').forEach(v=>v.preload='metadata');</script>'''.replace('OPTIONS',options))


if __name__=='__main__':main()
