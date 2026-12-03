import csv,json,math,statistics as st
from pathlib import Path
from collections import defaultdict,Counter
out=Path(__file__).resolve().parent
def metrics(v):
    neg=[r for r in v if r[0]<0]
    return [len(v),len(neg),len(neg)/len(v),st.median([r[0] for r in v]),st.median(r[0] for r in neg) if neg else None,
        sum(c<=-.2 for c,a,b,d in v),sum(a>=2*b for c,a,b,d in neg),sum(b>=2*a for c,a,b,d in neg),
        sum(c<=-.2 and max(a,b)>=2*min(a,b) for c,a,b,d in v),sum(d < -a*a for c,a,b,d in v),sum(d < -b*b for c,a,b,d in v)]
fields=["n","conflicts","rate","median_cosine","negative_median","cos_le_minus_02","negative_slot_ge_2x","negative_stack_ge_2x","strong_imbalanced","slot_adverse_first_order","stack_adverse_first_order"]
old=defaultdict(list)
with Path("var/research/575_layer_conflict_full_20261117/group_geometry.csv").open() as f:
    for r in csv.DictReader(f):
        if r["group"]!="ALL":continue
        key=(r["window"],r["stage"],r["type"])
        old[key].append((float(r["cosine"]),math.sqrt(float(r["a2"])),math.sqrt(float(r["b2"])),float(r["dot"])))
with (out/"prior_reanalysis.csv").open("w") as f:
    w=csv.writer(f);w.writerow(["window","stage","type",*fields])
    for k,v in sorted(old.items()):w.writerow([*k,*metrics(v)])
rows=list(csv.DictReader((out/"results.csv").open()))
groups=defaultdict(list)
seen=set()
for r in rows:
    key=(int(r['checkpoint']),r['stage'],r['group']);ident=(*key,int(r['trial']))
    assert ident not in seen;seen.add(ident)
    c,a,b,d=(float(r[k]) for k in ["cosine","slot_norm","stack_norm","dot"])
    assert a>0 and b>0 and math.isclose(c,d/a/b,abs_tol=1e-6)
    groups[key].append((c,a,b,d))
if len(rows)!=1440:
    print("completed metric rows:",len(rows),"/1440");quit()
assert len(groups)==30 and all(len(v)==48 for v in groups.values())
with (out/"summary.csv").open("w") as f:
    w=csv.writer(f);w.writerow(["checkpoint","stage","group",*fields])
    for k,v in sorted(groups.items()):
        m=metrics(v);w.writerow([*k,*m])
        if k[2]=="all" or k[1]=="before_open":print(k,m)
