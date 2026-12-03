import csv
import json
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
PREVIOUS = OUT.parent / "panda_rgb150_paired_10k_30k_30layouts"
RUN = Path("/mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130")
sys.path.insert(0,str(PREVIOUS))
from summarize import marks, paired_p

def read_rows(folder):
    return [json.loads(f.read_text()) for f in sorted(folder.glob("*.json"))]

def save_csv(path, rows):
    with path.open("w",newline="") as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def analyze():
    current=read_rows(OUT/"rows")
    assert len(current)==72
    rows=current+read_rows(PREVIOUS/"rows")
    for checkpoint in (10000,30000):
        rows += [dict(r,checkpoint=checkpoint) for r in json.loads((RUN/f"dev_{checkpoint:06}.json").read_text())]
    results={(r["seed"],r["task"],r["checkpoint"]):marks(r) for r in rows}
    assert len(rows)==len(results)==216
    summary=[]
    for split,seeds in (("matched30",range(126,156)),("dev6",range(120,126))):
        for task in ("slot","stack"):
            triplets=[[results[seed,task,c] for c in (10000,30000,50000)] for seed in seeds]
            for metric in triplets[0][0]:
                counts=[sum(triple[i][metric] for triple in triplets) for i in range(3)]
                gained=sum(not b[metric] and c[metric] for _,b,c in triplets)
                lost=sum(b[metric] and not c[metric] for _,b,c in triplets)
                summary.append(dict(split=split,task=task,outcome=metric,layouts=len(seeds),at_10k=counts[0],at_30k=counts[1],at_50k=counts[2],gain_30k_to_50k=gained,loss_30k_to_50k=lost,paired_exact_p=round(paired_p(gained,lost),6)))
    save_csv(OUT/"summary.csv",summary);save_csv(OUT/"rollouts_50k.csv",current)
    print((OUT/"summary.csv").read_text())

if __name__=="__main__":analyze()
