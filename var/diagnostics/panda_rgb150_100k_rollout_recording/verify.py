import json
import subprocess
from pathlib import Path

recordings = Path(__file__).resolve().parent
root = Path('/mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130')
media = Path('/home/eslab/lerobot/var/sites/panda-rgb-rollout-10k/dist/100k/media')
ORIGINALS = Path("/home/eslab/lerobot/var/diagnostics/panda_rgb150_direction_100k/rollouts.json")
METRICS = ("seed", "task", "steps", "lifted", "placed_order", "final_at_goal", "success")
raw = json.loads(ORIGINALS.read_text())
assert all(row["checkpoint"] == 100_000 for row in raw)
assert {(row["seed"], row["task"]) for row in raw} == {(s,t) for s in range(126,156) for t in ("slot","stack")}
SOURCE = [{k: row[k] for k in METRICS} for row in raw]
original = SOURCE
rows, checks = [], {}
diffs = {}
for row in original:
    tag = f'{row["seed"]}-{row["task"]}'
    mp4 = media/(tag+'.mp4')
    replay = json.loads((recordings/(tag+'.json')).read_text())
    rows.append(replay)
    if row != replay:
        diffs[tag] = {k:[v,replay.get(k)] for k,v in row.items() if v!=replay.get(k)}
    probe = json.loads(subprocess.check_output(
        ['ffprobe','-v','error','-select_streams','v:0','-show_entries',
         'stream=width,height,codec_name,pix_fmt,avg_frame_rate,nb_frames:format=duration','-of','json',str(mp4)]))
    stream = probe['streams'][0]
    assert (stream['width'],stream['height'],stream['codec_name'],stream['pix_fmt'],stream['avg_frame_rate']) == (1024,512,'h264','yuv420p','20/1')
    assert int(stream['nb_frames']) == replay['steps']
    assert float(probe['format']['duration']) == int(stream['nb_frames'])/20
    checksums = subprocess.check_output(['ffmpeg','-v','error','-i',str(mp4),'-frames:v','40','-vf','scale=320:160','-f','framemd5','-'],text=True)
    distinct = {line.rsplit(',',1)[1].strip() for line in checksums.splitlines() if line and not line.startswith('#')}
    assert len(distinct)>20,(tag,len(distinct))
    assert (media/(tag+'.jpg')).stat().st_size>0
    checks[tag]=dict(frames=int(stream['nb_frames']),duration=float(probe['format']['duration']),
                     first_40_distinct_frames=len(distinct))
for output in (media, recordings):
    (output/'replays.json').write_text(json.dumps(rows,ensure_ascii=False,indent=2)+'\n')
(recordings/'qa.json').write_text(json.dumps(dict(media=checks,original_differences=diffs),indent=2))
print('Replays',len(rows),'matched',len(rows)-len(diffs),'size MiB',round(sum(p.stat().st_size for p in media.glob('*.mp4'))/2**20,2))
print('Differences',json.dumps(diffs))
print('Distinct first 40 frames',[(k,x['first_40_distinct_frames']) for k,x in checks.items()])
