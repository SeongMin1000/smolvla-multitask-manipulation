import json,shutil,subprocess
from pathlib import Path
import numpy as np,cv2,matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
P=Path('var/sim/jaw_timing_audit_20261113');r=json.loads((P/'bidirectional.json').read_text());v=json.loads((P/'validation.json').read_text());m=json.loads((P/'measurements.json').read_text());sections=[];tab=[]
for epitem in r:
 ep=epitem['episode']
 if 'best_lag_frames' not in epitem:continue
 vr=next(t for t in v['per_episode'] if t['episode']==ep);tab.append(f'<tr><td>{ep}</td><td>{epitem["best_lag_frames"]:.2f}프레임 / {epitem["best_lag_ms"]:.0f}ms</td><td>{vr["same_time_mae_native"]:.2f} → {vr["shared_lag_mae_native"]:.2f}</td><td>{"후보 산출" if vr["split"]=="fit" else "추가 확인"}</td></tr>')
 fig,axs=plt.subplots(1,2,figsize=(11,4))
 for stage,col in [('opening','tab:blue'),('closing','tab:orange')]:
  rows=[x for x in m if x['episode']==ep and x['stage']==stage];axs[0].plot([x['state_q'] for x in rows],[x['gap'] for x in rows],'o-',label=stage,color=col)
 axs[0].set_xlabel('Recorded jaw state (native 0-100)');axs[0].set_ylabel('Image opening proxy (pixels)');axs[0].legend();axs[0].grid(alpha=.2)
 axs[1].plot(epitem['target_gaps_px'],epitem['q_difference_without_lag'],'o-',label='Same frame');axs[1].plot(epitem['target_gaps_px'],epitem['q_difference_with_lag'],'o-',label='Per-episode fitted apparent lag');axs[1].axhline(0,color='k',alpha=.3);axs[1].set_xlabel('Matched image opening (pixels)');axs[1].set_ylabel('Opening-state minus closing-state');axs[1].legend(fontsize=8);axs[1].grid(alpha=.2);fig.suptitle(f'Episode {ep}: real video vs real video; no simulation fit');fig.tight_layout();fig.savefig(P/f'ep{ep}_plot.png',dpi=140);plt.close(fig)
 # Short original RGB clips with actual frame/state captions; no timing shifts applied.
 vids=[]
 for stage in ['opening','closing']:
  d=np.load(P/f'ep{ep}_{stage}.npz');start=int(d['start']);frames=d['frames'];q=d['state'];rr=[x for x in m if x['episode']==ep and x['stage']==stage];begin=max(0,min(x['frame'] for x in rr)-start-3);end=min(len(frames),max(x['frame'] for x in rr)-start+4)
  writer=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','640x520','-r','30','-i','-','-c:v','libx264','-preset','veryfast','-crf','21','-pix_fmt','yuv420p','-movflags','+faststart',str(P/f'ep{ep}_{stage}.mp4')],stdin=subprocess.PIPE)
  for k in range(begin,end):
   im=np.vstack([frames[k],np.full((40,640,3),245,np.uint8)]);cv2.putText(im,f'ep{ep} {stage} frame{start+k} state={q[k]:.2f}',(5,506),0,.65,(0,0,0),1);writer.stdin.write(im.tobytes())
  writer.stdin.close();assert writer.wait()==0
  vids.append(f'<div><p>{"열기" if stage=="opening" else "빈 집게 닫기"}</p><video controls loop preload="metadata" onloadedmetadata="this.playbackRate=.25" src="ep{ep}_{stage}.mp4"></video></div>')
 sections.append(f'<section><h2>시연 {ep}</h2><div class="videos">'+''.join(vids)+f'</div><p>0.25배속 원본. 시작과 종료 장면을 비교했으며, 블록을 놓는 중간 구간은 닫기 분석에서 제외했다.</p><img src="ep{ep}_plot.png"><details><summary>실제 측정 영역 보기</summary><img src="ep{ep}_measurement_review.jpg"></details></section>')
html='''<!doctype html><html lang="ko"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>손목 영상·관절 기록 시차 검사</title><style>body{font:17px/1.6 system-ui;max-width:1100px;margin:30px auto;padding:0 20px;background:#f4f5f8;color:#202530}section{background:white;padding:22px;margin:24px 0;border-radius:12px}.videos{display:flex;gap:10px}.videos>div{width:50%}video,img{max-width:100%}table{border-collapse:collapse}th,td{border:1px solid #aaa;padding:9px}.notice{background:#fff0ca;padding:20px}</style><h1>손목 영상과 관절 상태: 열기·닫기 양방향 검사</h1><div class="notice"><b>결론:</b>시차 가능성을 뒷받침하지만, 하나의 고정 지연으로 확정할 수 없다. 같은 실제 카메라에서 같은 집게 간격을 비교했으며, 시연별 겉보기 시차는0.5~2.1프레임이었다. 3개 시연으로 산출한 약51ms 공통 보정은 별도 확인2개 중1개를 악화시켰다. 데이터·시뮬레이터·추론 큐에 시간 보정은 적용하지 않았다.</div><p>Task1·Task2가 섞인 로컬 자료932,830프레임/575에피소드 검색. ‘상태6미만에서40프레임 이내25초과로 열림’ 조건은0건. 반쯤 열린 시작 자세에서 더 여는 장면과 끝의 빈 집게 닫기 장면을 가진80개 중 분산 선택6개(20·35·51·67·83·99)를 검사했다.20은 양쪽에서 충분한 유효 외곽을 얻지 못해 제외,5개에서 비교했다. 원본상태27~30 근처의 좁은 공통구간이며 전체 각도 범위 검증이 아니다.</p><p>같은 시연의 실제 손목 영상끼리 비교하므로 MuJoCo의 CAD 영점이나 카메라 설정은 이 추정에 사용하지 않았다. 고정 집게 끝 아래20~50픽셀에서 가동 집게까지의 간격이 같은 순간을 열기·닫기 양쪽에서 찾고, 그때의 관절값이 맞도록 시간 이동을 탐색했다. 카메라 노출 시각을 직접 측정한 값이 아니며, 기계 유격·방향별 변형·흐림·분할 오차도 겉보기 시차에 섞일 수 있다.</p><table><tr><th>시연</th><th>시연별 맞춤 겉보기 시차</th><th>공통51ms 적용 전→후 오차*</th><th>역할</th></tr>'''+''.join(tab)+'''</table><p>*같은 영상 간격에서 열기·닫기 상태값의 평균 절대 차이. 단위0~100 native, mm·성공률이 아님.3개 후보 산출 후2개를 추가 확인했으며 데이터셋 미학습 성능검증이 아니다.83은1.41→0.32로 개선,99는0.68→1.24로 악화했다. 시연별 맞춤 잔차는 맞춘 데이터의 적합도이며 독립 검증 결과가 아니다.</p><h2>잡은 상태의 변화는 시차로 사라지는가?</h2><p>353·372의 강하게 닫힘/유지 구간을0~3프레임 앞당겨 다시 비교해도 변화량은 각각+1.56695/+1.49573으로 같았다. 안정 구간을 썼기 때문이다. 따라서 앞서 보였던 실물과 시뮬레이션의 하중 반응 차이를 이 짧은 시차만으로 설명할 수 없다.</p><p><b>후속 기준:</b>고정51ms를 적용하지 않고, 정지·안정 구간을 보정의 우선 기준으로 유지한다. 하중 상태에서는 가동 집게가 잘 보이는 다른 시점/Top 영상을 함께 확인해야, 물체 자세와 집게·모터 반응을 더 구분할 수 있다. 영점·배율·마찰·힘은 변경하지 않았다.</p>'''+''.join(sections)+'''<p><a href="validation.json">공통 시차 확인·안정구간 재검사</a> · <a href="bidirectional.json">시연별 탐색 수치</a> · <a href="measurements.json">프레임별 측정</a></p></html>''';(P/'index.html').write_text(html);shutil.copy2(__file__,P/'scripts'/Path(__file__).name);link=P.parent/'wrist_refine_color_guarded_20261112'/'jaw_timing'
if not link.exists():link.symlink_to('../jaw_timing_audit_20261113',target_is_directory=True)
print(P/'index.html')
