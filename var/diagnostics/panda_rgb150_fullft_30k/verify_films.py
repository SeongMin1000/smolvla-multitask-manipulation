import csv
import json
import subprocess
from pathlib import Path

out=Path(__file__).resolve().parent
dest=out.parents[1]/'sites/panda-rgb-rollout-10k/dist/fullft-30k-bias'
media=dest/'media'
rows=[r for r in csv.DictReader((out/'same_layout_demo.csv').open()) if r['color'] in ('red','green') and r['correct_order']=='True' and float(r['toward'])>0]
expect={r['seed']+'-'+r['color'] for r in rows}
clips=sorted([json.loads(f.read_text()) for f in media.glob('*.json')],key=lambda c:-c['offset'])
assert len(expect)==32 and {c['id'] for c in clips}==expect
for c in clips:
    stream=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate,nb_frames','-of','json',str(media/(c['id']+'.mp4'))]))['streams'][0]
    assert (stream['width'],stream['height'],stream['r_frame_rate'],int(stream['nb_frames']))==(1024,512,'20/1',len(c['y']))
    assert c['frames']==len(c['y']) and (c.get('source')=='trace' or c['replayMaxErrorMm']<=.25) and (media/(c['id']+'.jpg')).is_file()
    d=(c['y'][c['openingFrame']]+80) if c['color']=='red' else (80-c['y'][c['openingFrame']])
    assert abs(c['offset']-d)<.02
(dest/'clips.js').write_text('window.placementClips='+json.dumps(clips,separators=(',',':'))+';\n')
print(len(clips),'clips;',len({c['seed'] for c in clips}),'layouts; maximum replay error (mm)',max(c['replayMaxErrorMm'] for c in clips if 'replayMaxErrorMm' in c), 'trace-only', [c['id'] for c in clips if c.get('source')=='trace'])
