import csv,json,math,shutil
from pathlib import Path
D=Path('var/sites/panda-heldout-150/dist')
E=Path(__file__).resolve().parent
A=Path('/mnt/sda1/lerobot_experiments/panda_fixed_board_150_expert_only_30k_20261130/final_test/episodes.csv')
train={v['layout_id']:[x*1000 for x in v['spawn']] for v in json.loads((E.parent/'lerobot/meta/three_slot_layouts.json').read_text())}
groups={}
for r in csv.DictReader(A.open()):
    i=int(r['layout_id']);point=[x*1000 for x in json.loads(r['spawn'])];j=min(train,key=lambda k:math.dist(train[k],point))
    g=groups.setdefault(i,dict(id=i,xy=point,nearId=j,near=math.dist(point,train[j]),runs=[]))
    task=r['task'];replay=E/f'{i:02}-{task}.json'
    g['runs'].append(dict(task=task,success=r['success']=='True',xy=float(r['xy_error_mm']),lateral=float(r['lateral_mm']),steps=int(r['steps']),replay=json.loads(replay.read_text()) if replay.exists() else None))
assert len(groups)==25 and len(train)==50 and all(len(g['runs'])==3 for g in groups.values())
(D/'data.js').write_text('window.PANDA = '+json.dumps(dict(train=[dict(id=k,xy=v) for k,v in train.items()],rows=list(groups.values())),separators=(',',':'))+';\n')
shutil.copyfile(A,D/'episodes.csv')
