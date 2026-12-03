"""Separate the actual training log from the fixed-batch diagnostic at 50k/60k."""
import csv
import itertools
import json
from pathlib import Path

import numpy as np

out=Path(__file__).resolve().parent
training=Path("/mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130/step_metrics.csv")
with training.open() as f:
    rows=list(itertools.islice(csv.DictReader(f),60000))
assert [int(r['step']) for r in rows]==list(range(1,60001))
cos=np.array([float(r['cosine']) for r in rows])
assert np.array_equal(cos<0,[int(r['conflict']) for r in rows])
segments={}
for start,end in [(0,50000),(0,60000),(40000,50000),(50000,60000)]:
    c=cos[start:end]
    segments[f"{start+1}-{end}"]=dict(n=len(c),negative=int(sum(c<0)),median_cos=float(np.median(c)))
phase=out.parent/"panda_rgb150_phase_checkpoints"
def values(step):
    with (phase/f"{step:06}"/"combined.csv").open() as f: data=list(csv.DictReader(f))
    return {(int(r['trial']),r['region']):float(r['cosine']) for r in data}
before,after=values(50000),values(60000)
assert set(before)==set(after) and len(after)==240
paired={}
for name in ('grasp','red','yellow','green_place','whole'):
    a=np.array([before[i,name] for i in range(48)])
    b=np.array([after[i,name] for i in range(48)])
    paired[name]=dict(both_negative=int(sum((a<0)&(b<0))),new_negative=int(sum((a>=0)&(b<0))),
                      resolved=int(sum((a<0)&(b>=0))),neither=int(sum((a>=0)&(b>=0))),
                      median_paired_cosine_change=float(np.median(b-a)))
g=np.array([after[i,'grasp'] for i in range(48)])
h=np.array([after[i,'green_place'] for i in range(48)])
stat=dict(train=segments,matched_50_to_60=paired,green_cosine_lower_than_grasp_at_60=int(sum(h<g)),
          median_paired_green_minus_grasp_cosine_at_60=float(np.median(h-g)))
(out/"gradient_comparison.json").write_text(json.dumps(stat,indent=2))
