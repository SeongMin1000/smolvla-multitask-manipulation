import json
import subprocess
from pathlib import Path
out=Path(__file__).resolve().parent
font='/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc'
for color,label in [('wood','나무'),('green','초록')]:
    source=out/'confirmed'/f'050_{color}.json'
    if not source.exists():continue
    trial=json.loads(source.read_text())
    if not trial['eligible']:continue
    inputs=[]; filters=[]; durations=[]
    for n,(kind,goal) in enumerate([('expert','slot'),('expert','stack'),('policy','slot'),('policy','stack')]):
        branches=[r for r in trial['branches'] if r['kind']==kind and r['goal']==goal]
        b=next(r for r in branches if r['correct']) if kind=='expert' else branches[0]
        name=f"050_{color}_{kind}_{goal}"+('_clear' if b['clear_route'] else '')+".mp4"
        f=out/'confirmed'/name if b.get('extended') else out/name
        dur=float(subprocess.check_output(['ffprobe','-v','error','-show_entries','format=duration','-of','csv=p=0',str(f)]).strip())
        durations.append(dur);inputs.extend(['-i',str(f)])
        title=('자동 시연' if kind=='expert' else 'Panda 15만')+'  ·  '+('슬롯 지시' if goal=='slot' else '적층 지시')
        status='안착 확인' if b['correct'] else ('시간 종료' if not b['stable'] else '안착 기준 미충족')
        filters.append(f"[{n}:v]tpad=stop_mode=clone:stop_duration=25,pad=512:300:0:44,drawtext=fontfile={font}:text='{title}':fontsize=22:fontcolor=white:x=10:y=7,drawtext=fontfile={font}:text='{status}':fontsize=18:fontcolor=yellow:box=1:boxcolor=black@0.75:x=8:y=h-th-6:enable='gte(t,{dur-.11:.2f})'[s{n}]")
    filters.append(f"[s0][s1][s2][s3]xstack=inputs=4:layout=0_0|512_0|0_300|512_300,pad=1024:648:0:0,drawtext=fontfile={font}:text='EP 50  ·  {label}  |  각 패널은 외부 · 손목 화면   |   종료된 패널은 마지막 장면 유지':fontsize=20:fontcolor=white:x=10:y=609[v]")
    result=out/f'compare_050_{color}.mp4'
    subprocess.run(['ffmpeg','-hide_banner','-loglevel','error','-nostdin','-y',*inputs,'-filter_complex',';'.join(filters),'-map','[v]','-an','-t',str(max(durations)),'-c:v','libx264','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(result)],check=True)
    print(result.name,max(durations))
