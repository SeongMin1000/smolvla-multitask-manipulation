import json
import subprocess
from pathlib import Path

recordings = Path(__file__).resolve().parent
root = Path('/mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130')
media = Path('/home/eslab/lerobot/var/sites/panda-rgb-rollout-10k/dist/media')
original = json.loads((root/'dev_010000.json').read_text())
rows = []
diffs = {}
for row in original:
    tag = f'{row["seed"]}-{row["task"]}'
    mp4 = media/(tag+'.mp4')
    replay = json.loads((recordings/(tag+'.json')).read_text())
    rows.append(replay)
    if row != replay:
        diffs[tag]={k:[v,replay.get(k)] for k,v in row.items() if v != replay.get(k)}
    probe = json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries',
        'stream=width,height,codec_name,pix_fmt,avg_frame_rate,nb_frames:format=duration','-of','json',str(mp4)]))
    stream = probe['streams'][0]
    assert (stream['width'],stream['height'],stream['codec_name'],stream['pix_fmt'],stream['avg_frame_rate']) == (1024,512,'h264','yuv420p','2/1')
    assert int(stream['nb_frames'])==(replay['steps']+9)//10
    assert float(probe['format']['duration']) == int(stream['nb_frames']) / 2
(media/'replays.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
print('Replays',len(rows),'matched',len(rows)-len(diffs),'media MiB',round(sum(p.stat().st_size for p in media.glob('*.mp4'))/2**20,2))
print('Differences',json.dumps(diffs))
