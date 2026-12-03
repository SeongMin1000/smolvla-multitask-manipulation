"""Expose the original 20 Hz trajectories and the independent camera replay outcomes."""
import json
import sys
import time
from pathlib import Path

import numpy as np

work=Path(__file__).resolve().parent
run=Path("/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201")
step = next((int(arg) for arg in sys.argv[1:] if arg.isdecimal()), 100000)
assert step in (30000, 60000, 100000)
checkpoint = f"{step:06d}"
logs = (run / "rollout_recording") if step == 100000 else work / checkpoint
orig = run / "heldout" / checkpoint
site=work.parents[2]/"var/sites/panda-rgb-rollout-10k/dist"/f"fullft-{step//1000}k"
fields=("seed","task","success","steps","lifted","placed_order","final_at_goal")
def subset(row):
    return {k:row[k] for k in fields}
def publish(path, string):
    temp=path.with_suffix(path.suffix+".tmp")
    temp.write_text(string)
    temp.replace(path)
rows=[]
for path in sorted(orig.glob("*.npz")):
    with np.load(path) as data:
        meta=json.loads(str(data["meta"]))
    assert meta["checkpoint"] == step
    rows.append(subset(meta))
assert len(rows)==60 and len({(r['task'],r['seed']) for r in rows})==60
if "--traces" in sys.argv:
    for row in rows:
        tag=f"{row['seed']}-{row['task']}"
        with np.load(orig/(tag+".npz")) as d:
            meta=json.loads(str(d["meta"]))
            assert row==subset(meta)
            # Three block centers and wrist (y, x, z - table_z), then each two-finger grasp flag.
            xyz=np.concatenate((d["pos"],d["wrist"][:,None,:]),axis=1)
            xyz[:,:,2]-=meta["table_z"]
            trace=np.column_stack((xyz[:,:,[1,0,2]].reshape(-1,12)*1000,d["grasp"]))
            assert trace.shape==(row['steps'],15) and np.isfinite(trace).all()
            trace.astype("<f4").tofile(site/"traces"/(tag+".bin"))
    publish(site/"original.js","const original="+json.dumps(rows,separators=(',',':'))+";\n")
while True:
    ready=[]
    for row in rows:
        tag=f"{row['seed']}-{row['task']}"
        log=logs/(tag+".json")
        if log.is_file() and all((site/'media'/(tag+ext)).is_file() for ext in ('.mp4','.jpg')):
            try: replay=subset(json.loads(log.read_text()))
            except json.JSONDecodeError: continue
            assert (row["seed"],row["task"])==(replay["seed"],replay["task"])
            ready.append(replay)
    payload=json.dumps(ready,separators=(',',':'))
    publish(site/"catalog.json",payload)
    publish(site/"catalog.js","const recorded="+payload+";\n")
    if "--watch" not in sys.argv or len(ready)==len(rows):
        break
    time.sleep(4)
