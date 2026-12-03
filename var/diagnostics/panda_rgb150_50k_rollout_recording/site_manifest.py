"""Make new locally recorded rollouts visible as each verified file is completed."""
import json
import time
from pathlib import Path

recordings = Path(__file__).resolve().parent
root = recordings.parents[2]
dest = root / 'var/sites/panda-rgb-rollout-10k/dist/50k'
prior = recordings.parent / 'panda_rgb150_paired_50k/rows'
seeds = range(126, 156)
tasks = ('slot', 'stack')

def write(path, value):
    temp = path.with_suffix(path.suffix+'.tmp')
    temp.write_text(value,encoding='utf-8')
    temp.replace(path)

def read(path):
    return json.loads(path.read_text())

fields = ('seed', 'task', 'steps', 'lifted', 'placed_order', 'final_at_goal', 'success')
original = [{k:r[k] for k in fields} for s in seeds for t in tasks for r in [read(prior / f'50000-{t}-{s}.json')]]
write(dest/'original.js','const original = '+json.dumps(original,separators=(',',':'))+';\n')
previous = -1
while True:
    ready = []
    for ref in original:
        tag = f"{ref['seed']}-{ref['task']}"
        meta = recordings / (tag+'.json')
        if not meta.exists() or not all((dest/'media'/(tag+ext)).exists() for ext in ('.mp4','.jpg')):
            continue
        try:
            replay = read(meta)
        except json.JSONDecodeError:
            continue
        assert (replay['seed'],replay['task'])==(ref['seed'],ref['task'])
        ready.append({k:replay[k] for k in fields})
    if previous != len(ready):
        serialized = json.dumps(ready,separators=(',',':'))
        write(dest/'catalog.json',serialized)
        write(dest/'catalog.js','const recorded = '+serialized+';\n')
        print('clips available',len(ready),flush=True)
        previous = len(ready)
    if len(ready)==len(original):
        break
    time.sleep(3)
