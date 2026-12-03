"""Track fixed-scene image features and compare recorded-joint camera motion.

No per-frame object fitting, policy calls, or deployed calibration changes.
"""
from __future__ import annotations

import hashlib
import json
import subprocess

import cv2
import numpy as np
import pyarrow.parquet as pq

from lerobot.grad_project.simulation.audit_wrist_image_geometry import DATA
from lerobot.grad_project.simulation.diagnose_close_block_pose import ANNOTATIONS, BASE, ROOT, read
from lerobot.grad_project.simulation.environment import SO101Environment

OUT = ROOT/'var/sim/stationary_camera_motion_20261116'
SPECS = {353:(350,410,356),372:(378,430,384)}


def write(name,value):
    (OUT/name).write_text(json.dumps(value,indent=2,allow_nan=False))


def decode(meta,camera,start,end):
    key='videos/observation.images.'+camera
    path=DATA/key/f"chunk-{int(meta[key+'/chunk_index']):03d}"/f"file-{int(meta[key+'/file_index']):03d}.mp4"
    timestamp=float(meta[key+'/from_timestamp'])+start/30
    data=subprocess.check_output(['ffmpeg','-v','error','-ss',str(timestamp),'-threads','1','-c:v','libdav1d','-i',str(path),'-frames:v',str(end-start+1),'-f','rawvideo','-pix_fmt','rgb24','pipe:1'])
    return np.frombuffer(data,np.uint8).reshape(end-start+1,480,640,3)


def track(images,anchor,mask,kind):
    gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in images]
    hsv=[cv2.cvtColor(im,cv2.COLOR_RGB2HSV) for im in images]
    points=cv2.goodFeaturesToTrack(gray[anchor],maxCorners=100,qualityLevel=.002,minDistance=4,mask=mask.astype('uint8')*255,blockSize=5)
    if points is None:raise RuntimeError('No feature points')
    points=points.reshape(-1,2)
    tracks=np.full((len(images),len(points),2),np.nan);valid=np.zeros((len(images),len(points)),bool)
    tracks[anchor]=points;valid[anchor]=True
    for step in [-1,1]:
        for t in range(anchor+step,len(images) if step>0 else -1,step):
            prev=t-step;ids=np.flatnonzero(valid[prev])
            if len(ids)==0:break
            old=tracks[prev,ids].astype('float32').reshape(-1,1,2)
            new,status,_=cv2.calcOpticalFlowPyrLK(gray[prev],gray[t],old,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.001))
            back,bs,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[prev],new,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.001))
            xy=new.reshape(-1,2)
            good=(status.ravel()>0)&(bs.ravel()>0)&(np.linalg.norm(back.reshape(-1,2)-old.reshape(-1,2),axis=1)<.6)
            good&=(xy[:,0]>4)&(xy[:,0]<635)&(xy[:,1]>4)&(xy[:,1]<475)
            for j in np.flatnonzero(good):
                x,y=np.rint(xy[j]).astype(int);patch=hsv[t][y-2:y+3,x-2:x+3]
                if kind=='block':
                    semantic=((patch[...,0]<18)|(patch[...,0]>165))&(patch[...,1]>40)&(patch[...,2]>20)
                else:
                    semantic=(patch[...,2]<130)
                if semantic.mean()<.5:good[j]=False
            valid[t,ids[good]]=True;tracks[t,ids[good]]=xy[good]
    return {'points':points,'tracks':tracks,'valid':valid}


def masks(im,ep,frame,camera):
    h=cv2.cvtColor(im,cv2.COLOR_RGB2HSV)
    if camera=='wrist':
        block=np.zeros((480,640),np.uint8);cv2.fillConvexPoly(block,np.array(ANNOTATIONS[ep,frame],int),1)
        block=cv2.erode(block,np.ones((9,9),np.uint8)).astype(bool)
        goal=(h[...,2]<105)&(h[...,1]<190)
        roi=np.zeros_like(goal);roi[320:435,345:620]=True;goal&=roi
    else:
        block=((h[...,0]<16)|(h[...,0]>166))&(h[...,1]>60)&(h[...,2]>25)
        roi=np.zeros_like(block);roi[220:285,285:345]=True;block&=roi
        goal=np.zeros_like(block);goal[280:330,190:430]=True
        goal&=(h[...,2]<105)
    return {'block':block,'goal':goal}


def main():
    OUT.mkdir(exist_ok=True)
    metas={r['episode_index']:r for r in pq.read_table(DATA/'meta/episodes/chunk-000/file-000.parquet',filters=[('episode_index','in',list(SPECS))]).to_pylist()}
    table=pq.read_table(DATA/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','observation.state'],filters=[('episode_index','in',list(SPECS))]).to_pylist()
    saved=[]
    for ep,(start,end,anchor) in SPECS.items():
        states={int(r['frame_index']):r['observation.state'] for r in table if r['episode_index']==ep}
        packed={'frames':np.arange(start,end+1),'state_frames':np.arange(start-8,end+9),'states':np.array([states[f] for f in range(start-8,end+9)])}
        for camera in ['top','wrist']:
            images=decode(metas[ep],camera,start,end)
            old=cv2.cvtColor(cv2.imread(str(ROOT/f'var/sim/wrist_image_geometry_audit_20261115/ep{ep}_f{anchor}_real_{camera}.png')),cv2.COLOR_BGR2RGB)
            assert np.array_equal(images[anchor-start],old),'decode index mismatch'
            cv2.imwrite(str(OUT/f'ep{ep}_{camera}_anchor.png'),cv2.cvtColor(images[anchor-start],cv2.COLOR_RGB2BGR))
            for kind,mask in masks(images[anchor-start],ep,anchor,camera).items():
                result=track(images,anchor-start,mask,kind)
                for key,value in result.items():packed[camera+'_'+kind+'_'+key]=value
                print(ep,camera,kind,'points',len(result['points']),'survive',int(result['valid'][-1].sum()),flush=True)
            # Store lossless selected source frames, plus full original clip for review.
            for f in sorted({start,end,anchor,*range(start,end+1,10)}):
                cv2.imwrite(str(OUT/f'ep{ep}_f{f}_{camera}.png'),cv2.cvtColor(images[f-start],cv2.COLOR_RGB2BGR))
            clip=OUT/f'ep{ep}_{camera}_real.mp4'
            proc=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','640x480','-r','30','-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(clip)],stdin=subprocess.PIPE)
            proc.communicate(images.tobytes());assert proc.returncode==0
        np.savez_compressed(OUT/f'ep{ep}_tracks.npz',**packed)
        saved.append({'episode':ep,'start':start,'end':end,'anchor':anchor,'metadata':metas[ep]})
    write('manifest.json',saved)


def analyze():
    summaries=[];lagrows=[]
    lags=np.arange(-6,6.01,.5)
    for ep,(start,end,anchor) in SPECS.items():
        z=np.load(OUT/f'ep{ep}_tracks.npz');frames=z['frames'];ai=anchor-start
        e=SO101Environment(BASE/f'ep{ep}/scene.xml',read(BASE/f'ep{ep}/config.json'),render=False)
        cid=e.id('camera','wrist');f=240/np.tan(np.deg2rad(e.model.cam_fovy[cid])/2)
        cache={}
        def camera(frame):
            sf=z['state_frames'];states=z['states'];q=np.array([np.interp(frame,sf,states[:,j]) for j in range(6)])
            key=tuple(np.round(q[:5],8))
            if key not in cache:
                e.set_pose(q);cache[key]=(e.data.cam_xpos[cid].copy(),e.data.cam_xmat[cid].reshape(3,3).copy())
            return cache[key]
        def prediction(points,height,lag):
            origin,rotation=camera(anchor+lag)
            ray=np.c_[(points[:,0]-320)/f,-(points[:,1]-240)/f,-np.ones(len(points))]@rotation.T
            distance=(height-origin[2])/ray[:,2]
            assert np.all(distance>0)
            world=origin+ray*distance[:,None]
            result=[]
            for frame in frames:
                p,r=camera(frame+lag);v=(world-p)@r
                result.append(np.c_[320+f*v[:,0]/-v[:,2],240-f*v[:,1]/-v[:,2]])
            return np.array(result)
        stationary=[]
        # Same persistent physical texture features throughout the interval.
        for kind in ['block','goal']:
            valid=z[f'top_{kind}_valid'];persistent=valid[ai:].all(0)
            d=z[f'top_{kind}_tracks'][:,persistent]-z[f'top_{kind}_points'][persistent]
            assert persistent.sum()>=3
            median=np.median(d,axis=1)
            stationary.append(median)
        relative=stationary[0]-stationary[1]
        summary={'episode':ep,'anchor':anchor,'top_block_persistent_points':int(z['top_block_valid'][ai:].all(0).sum()),'top_goal_persistent_points':int(z['top_goal_valid'][ai:].all(0).sum()),
                 'top_relative_median_displacement_max_px_after_anchor':float(np.linalg.norm(relative[ai:],axis=1).max()),
                 'top_relative_displacement_px':[[float(v) if np.isfinite(v) else None for v in xy] for xy in relative],'motion':{}}
        predictions={}
        for kind,height in [('block',.0201),('goal',.0003)]:
            tracks=z[f'wrist_{kind}_tracks'];valid=z[f'wrist_{kind}_valid']
            # Common reference-indexed tracks for every candidate; no refit per
            # frame. Minimum3points after anchor, reported counts retained.
            counts=valid.sum(1);usable=(frames>anchor)&(counts>=3)
            assert usable.sum()>5
            scores=[]
            for lag in lags:
                pred=prediction(z[f'wrist_{kind}_points'],height,float(lag))
                err=np.linalg.norm(pred-tracks,axis=2)
                per=[float(np.sqrt(np.mean(err[i,valid[i]]**2))) if usable[i] else None for i in range(len(frames))]
                # Equal frame weighting, not favoring frames with more texture.
                score=float(np.sqrt(np.mean([v*v for v in per if v is not None])))
                scores.append({'episode':ep,'kind':kind,'lag_frames':float(lag),'frame_equal_rms_px':score,'frame_rms_px':per})
                if lag==0:predictions[kind+'_baseline']=pred
            best=min(scores,key=lambda r:r['frame_equal_rms_px']);base=next(r for r in scores if r['lag_frames']==0)
            predictions[kind+'_best_lag']=prediction(z[f'wrist_{kind}_points'],height,best['lag_frames'])
            summary['motion'][kind]={'tracked_counts':counts.tolist(),'usable_frames':frames[usable].tolist(),'baseline_rms_px':base['frame_equal_rms_px'],'best_lag_frames':best['lag_frames'],'best_lag_ms':best['lag_frames']/30*1000,'best_rms_px':best['frame_equal_rms_px'],'baseline_frame_rms_px':base['frame_rms_px'],'best_frame_rms_px':best['frame_rms_px']}
            lagrows.extend(scores)
        np.savez_compressed(OUT/f'ep{ep}_predictions.npz',**predictions)
        summaries.append(summary);e.close();print('SUMMARY',ep,[(k,round(v['baseline_rms_px'],2),v['best_lag_frames'],round(v['best_rms_px'],2)) for k,v in summary['motion'].items()],flush=True)
    # Time-shift selected using353, applied to372 with unchanged feature sets.
    for kind in ['block','goal']:
        shift=summaries[0]['motion'][kind]['best_lag_frames']
        check=next(r for r in lagrows if r['episode']==372 and r['kind']==kind and r['lag_frames']==shift)
        summaries[1]['motion'][kind]['lag_selected_on353_frames']=shift
        summaries[1]['motion'][kind]['rms_with353_lag_px']=check['frame_equal_rms_px']
    write('motion_summary.json',summaries);write('lag_sweep.json',lagrows)
    write('protocol.json',{'intervals':SPECS,'control':'No per-frame block pose, camera or joint fit. Feature world positions inferred ONCE at anchor by ray-plane intersection; not measured world points or object resizing.',
                          'planes_m':{'block_top':.0201,'goal':.0003},'pixel_error':'Same physical tracked feature pixel vs recorded-joint FK projection, anchored zero at reference. Equal frame weighting. Not mm error or rollout metric.',
                          'tracking':'Pyramidal LK; forward/back error<0.6px, in-frame and color-neighborhood gate; fixed reference identities; no re-detection. At least3points per scored frame. Secondary full-chain cycle<=2px gate rejects entire tracks; pre-gate results retained, see cycle_filter.json. Lost points excluded with counts reported.',
                          'timing':'Image frame t compared to interpolated state t+lag; -6..6frames in0.5steps. Best on same interval diagnostic;353-selected lag transferred to372.',
                          'limits':'Top stationarity is approximate 2D evidence; block roll/pitch and plane error not uniquely ruled out. Residual cannot uniquely distinguish camera mount/kinematic errors, image timing, rolling shutter, tracking drift or deformability.'})


def report():
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    summaries=read(OUT/'motion_summary.json');manifest=read(OUT/'manifest.json')
    quality=[]
    for row in summaries:
        ep=row['episode'];start,end,anchor=SPECS[ep];ai=anchor-start
        z=np.load(OUT/f'ep{ep}_tracks.npz');pred=np.load(OUT/f'ep{ep}_predictions.npz')
        meta=next(m['metadata'] for m in manifest if m['episode']==ep)
        wrist=decode(meta,'wrist',start,end);top=decode(meta,'top',start,end)
        gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in wrist]
        for kind in ['block','goal']:
            valid=z[f'wrist_{kind}_valid'];last=int(np.flatnonzero((np.arange(len(gray))>ai)&(valid.sum(1)>=3))[-1]);ids=np.flatnonzero(valid[last])
            xy=z[f'wrist_{kind}_tracks'][last,ids].astype('float32').reshape(-1,1,2);good=np.ones(len(ids),bool)
            for t in range(last,ai,-1):
                xy,status,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[t-1],xy,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.001))
                good&=status.ravel()>0
            errors=np.linalg.norm(xy.reshape(-1,2)-z[f'wrist_{kind}_points'][ids],axis=1)
            quality.append({'episode':ep,'kind':kind,'endpoint_frame':start+last,'persistent_endpoint_points':len(ids),'reverse_status_valid':int(good.sum()),'cycle_return_rms_px':float(np.sqrt(np.mean(errors[good]**2))) if good.any() else None,'cycle_return_max_px':float(errors[good].max()) if good.any() else None})
        proc=subprocess.Popen(['ffmpeg','-y','-v','error','-f','rawvideo','-pix_fmt','rgb24','-s','1280x480','-r','30','-i','-','-an','-c:v','libx264','-crf','18','-pix_fmt','yuv420p','-movflags','+faststart',str(OUT/f'ep{ep}_motion_overlay.mp4')],stdin=subprocess.PIPE)
        for i,frame in enumerate(z['frames']):
            a=top[i].copy();b=wrist[i].copy()
            for kind,color in [('block',(0,255,70)),('goal',(0,210,255))]:
                tv=z[f'top_{kind}_valid'][i]
                for xy in z[f'top_{kind}_tracks'][i,tv]:cv2.circle(a,tuple(np.rint(xy).astype(int)),2,color,-1)
                valid=z[f'wrist_{kind}_valid'][i]
                for j in np.flatnonzero(valid):
                    real=z[f'wrist_{kind}_tracks'][i,j];sim=pred[kind+'_baseline'][i,j]
                    if np.isfinite(sim).all() and np.max(abs(sim))<10000:
                        r=tuple(np.rint(real).astype(int));s=tuple(np.rint(sim).astype(int));cv2.line(b,r,s,(255,150,20),1);cv2.drawMarker(b,s,(255,150,20),cv2.MARKER_CROSS,7,1);cv2.circle(b,r,2,color,-1)
            for im,title in [(a,f'EP{ep} F{frame} TOP: stationary check'),(b,'REAL tracks vs FK prediction (orange +)')]:
                cv2.rectangle(im,(0,0),(640,30),(0,0,0),-1);cv2.putText(im,title,(8,21),0,.5,(255,255,255),1)
            combined=np.hstack([a,b]);proc.stdin.write(combined.tobytes())
            if frame in [anchor,anchor+10,end]:cv2.imwrite(str(OUT/f'ep{ep}_f{frame}_overlay.jpg'),cv2.cvtColor(combined,cv2.COLOR_RGB2BGR))
        proc.stdin.close();assert proc.wait()==0
        fig,axes=plt.subplots(3,1,figsize=(10,9),sharex=True)
        for kind in ['block','goal']:
            m=row['motion'][kind];axes[0].plot(z['frames'],m['baseline_frame_rms_px'],label=kind+' / same frame')
            axes[0].plot(z['frames'],m['best_frame_rms_px'],'--',label=kind+' / fitted lag')
            axes[1].plot(z['frames'],m['tracked_counts'],label=kind)
        rel=np.array([[np.nan if v is None else v for v in xy] for xy in row['top_relative_displacement_px']])
        axes[2].plot(z['frames'],np.linalg.norm(rel,axis=1),label='Top block motion relative to goal')
        axes[0].set_ylabel('Motion residual RMS (pixels)');axes[1].set_ylabel('Surviving wrist features');axes[2].set_ylabel('Top displacement (pixels)');axes[2].set_xlabel('Recorded frame')
        for ax in axes:ax.axvline(anchor,color='gray',linestyle=':');ax.legend();ax.grid(alpha=.25)
        fig.suptitle(f'Episode {ep}: fixed planes, anchored once, no per-frame object fit');fig.tight_layout();fig.savefig(OUT/f'ep{ep}_motion_plot.png',dpi=140);plt.close(fig)
    write('tracking_cycle_quality.json',quality)
    html='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>정지 블록과 손목 카메라 이동 검사</title><style>body{background:#151c27;color:#edf1f7;font:17px/1.6 sans-serif;max-width:1300px;margin:24px auto;padding:0 16px}video,img{width:100%;height:auto}table{border-collapse:collapse}td,th{border:1px solid #567;padding:9px}a{color:#85caff}.box{background:#243145;padding:15px}button{font:inherit;margin:6px;padding:5px 12px}</style><h1>블록을 고정하고 손목 카메라의 이동을 검사</h1>
<p>영상·관절값: 원본865 시연353·372. 블록 크기4×4×2cm. 물체 위치를 프레임마다 다시 맞추지 않았습니다. 기본 설정 변경·모델 추론 없음.</p>
<div class="box">왼쪽은 실제 Top 영상, 오른쪽은 실제 손목 영상입니다. 초록 점=실제 블록 추적점, 하늘색 점=실제 목표선 추적점, 주황 십자=같은 관절 기록으로 계산한 위치입니다. 주황 선의 길이가 실제 이동과 계산된 이동의 차이입니다. 오른쪽은 시뮬 RGB 렌더가 아니라 실제 영상 위 기구학 예측 표시입니다.</div>
<p>기준 프레임에서 실제 점을 블록 윗면 높이20.1mm 또는 목표선 높이0.3mm에 한 번 투영했습니다. 이후 세계좌표를 고정하고 관절값에 따른 카메라 이동만 적용했습니다. 따라서 기준 프레임 오차는 정의상0이며, 이 비교는 절대 위치 보정의 정확성을 검증하지 않습니다.</p>
<table><tr><th>시연</th><th>Top 블록 변위 최대</th><th>손목 블록 이동 오차</th><th>목표선 이동 오차</th><th>353에서 고른 시간차를372에 적용</th></tr>'''
    for row in summaries:
        b,g=row['motion']['block'],row['motion']['goal']
        check=f'블록 {b["rms_with353_lag_px"]:.1f}px / 목표선 {g["rms_with353_lag_px"]:.1f}px' if row['episode']==372 else '시간차 선택에 사용'
        html+=f'<tr><td>{row["episode"]}</td><td>{row["top_relative_median_displacement_max_px_after_anchor"]:.2f}px</td><td>{b["baseline_rms_px"]:.1f}px</td><td>{g["baseline_rms_px"]:.1f}px</td><td>{check}</td></tr>'
    html+='</table><p>지표는 추적 가능한 프레임의 화면 이동 RMS입니다. 블록과 목표선의 평가 길이는 다릅니다. Top 값은 끝까지 남은 같은 추적점들의 중간 변위에서 목표선의 움직임을 뺀 값입니다. 실제 3D 정지나 mm 정확도를 증명하는 수치는 아닙니다.</p><p><b>해석:</b>블록이 크게 움직이지 않는 구간에서도 손목 화면 이동이 현재 기구학 예측과 맞지 않습니다. 목표선에서도 차이가 있어 블록 높이만의 문제로 설명하기 어렵습니다. 시간차를 이동시켜도 차이가 남으며, 카메라 장착·화각·관절 변환·영상 동기·추적 오차를 아직 하나로 분리하지 못했습니다.</p><p>시간차 탐색은±6프레임,0.5프레임 간격입니다. 영상t와 관절t+시간차를 비교했습니다. 각 구간에 맞춘 최적값은 측정된 하드웨어 지연이 아닙니다.372 목표선의 최적값은 탐색 끝인−6프레임에 걸렸으므로 지연값으로 채택할 수 없습니다.</p>'
    for row in summaries:
        ep=row['episode'];html+=f'<h2>에피소드{ep}</h2><button onclick="document.getElementById(\'v{ep}\').playbackRate=.25">0.25배속</button><button onclick="document.getElementById(\'v{ep}\').playbackRate=1">1배속</button><video id="v{ep}" controls loop preload="metadata" src="ep{ep}_motion_overlay.mp4"></video><img src="ep{ep}_motion_plot.png"><p>점이3개 미만으로 남은 프레임은 오차 계산에서 제외했습니다. 후반의 소수 추적점은 블록 아래쪽에 모여 있어 전체면의 변형을 대표하지 못합니다.</p>'
    html+='<h2>추적 품질</h2><p>양방향 한 프레임 추적 오차0.6px 미만과 색상 검사를 통과한 점만 사용했습니다. 이후 구간 끝에서 역방향으로 기준 프레임까지 다시 추적하여 왕복 오차2px를 넘는 점의 전체 궤적을 제외했습니다. 제외 전 결과도 보존했습니다. 이는 추적의 내부 일관성 검사이며 독립적인 실제 좌표 검증은 아닙니다.</p><pre>'+json.dumps(quality,indent=2)+'</pre><p><a href="motion_summary.json">수치·평가 프레임</a> · <a href="lag_sweep.json">시간차 탐색</a> · <a href="tracking_cycle_quality.json">추적 왕복 검사</a> · <a href="cycle_filter.json">제외한 추적점</a> · <a href="protocol.json">조건·한계</a></p></html>'
    (OUT/'index.html').write_text(html)
    link=ROOT/'var/sim/wrist_refine_color_guarded_20261112/stationary_motion'
    if not link.exists():link.symlink_to('../'+OUT.name,target_is_directory=True)
    print('QUALITY',quality,flush=True)


def cycle_filter():
    """Secondary audit: exclude entire track if full-chain return exceeds2px."""
    from shutil import copy2
    for name in ['motion_summary.json','lag_sweep.json','tracking_cycle_quality.json']:
        dest=OUT/('before_cycle_filter_'+name)
        if not dest.exists():copy2(OUT/name,dest)
    manifest=read(OUT/'manifest.json');audits=[]
    for ep,(start,end,anchor) in SPECS.items():
        ai=anchor-start;path=OUT/f'ep{ep}_tracks.npz';old=np.load(path);z={k:old[k] for k in old.files}
        meta=next(m['metadata'] for m in manifest if m['episode']==ep)
        images=decode(meta,'wrist',start,end);gray=[cv2.cvtColor(im,cv2.COLOR_RGB2GRAY) for im in images]
        for kind in ['block','goal']:
            key=f'wrist_{kind}_valid';backup=key+'_before_cycle'
            if backup not in z:z[backup]=z[key].copy()
            valid=z[backup].copy();tracks=z[f'wrist_{kind}_tracks'];points=z[f'wrist_{kind}_points']
            last=np.array([np.flatnonzero(valid[:,j])[-1] for j in range(len(points))]);errors=np.zeros(len(points))
            for endpoint in sorted(set(last)):
                if endpoint<=ai:continue
                ids=np.flatnonzero(last==endpoint);xy=tracks[endpoint,ids].astype('float32').reshape(-1,1,2);ok=np.ones(len(ids),bool)
                for t in range(endpoint,ai,-1):
                    xy,status,_=cv2.calcOpticalFlowPyrLK(gray[t],gray[t-1],xy,None,winSize=(21,21),maxLevel=3,criteria=(cv2.TERM_CRITERIA_EPS|cv2.TERM_CRITERIA_COUNT,40,.001));ok&=status.ravel()>0
                errors[ids]=np.linalg.norm(xy.reshape(-1,2)-points[ids],axis=1);errors[ids[~ok]]=1e6
            rejected=errors>2.;valid[:,rejected]=False;z[key]=valid
            audits.append({'episode':ep,'kind':kind,'threshold_px':2.,'point_count':len(points),'rejected_ids':np.flatnonzero(rejected).tolist(),'return_errors_px':errors.tolist(),'last_valid_frames':(last+start).tolist()})
        np.savez_compressed(path,**z)
    write('cycle_filter.json',audits)
    print('CYCLE FILTER',[(a['episode'],a['kind'],len(a['rejected_ids'])) for a in audits],flush=True)


if __name__=='__main__':
    import sys
    if '--cycle-filter' in sys.argv:cycle_filter()
    elif '--report' in sys.argv:report()
    elif '--analyze' in sys.argv:analyze()
    else:main()
