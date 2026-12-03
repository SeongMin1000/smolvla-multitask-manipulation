from boards import *
import csv
sources=['var/research/task1_paths_353_vs_120/cycles.csv','var/research/task2_paths_222_vs_120/cycles.csv']
releases={}
for source in sources:
    for e in csv.DictReader(open(source)):
        if e['source']=='old': releases[int(e['ep']),e['color']]=int(e.get('event') or e['r'])
def extra(ep):
    starts=[releases[ep,c] for c in ['Red','Yellow','Wood','Green'] if (ep,c) in releases]
    ns=sorted(set(n for start in starts for n in [start-6,start+15,start+35,start+51,start+70,start+88,start+106] if 0<=n<META[ep]['length']))
    c,s=stream(ep); res=[]
    try:
        for n in ns:
            det=detect(frame(ep,c,s,n))
            if det:res.append(dict(ep=ep,frame=n,grid=det[0].tolist(),uv=det[1].tolist()))
    finally:c.close()
    return len(ns),res
if __name__=='__main__':
    eps=sorted(set(range(0,353,3))|set(range(353,575,2))|{372,400,451,525,574,117,352})
    n=0
    with ThreadPoolExecutor(max_workers=6) as pool,(OUT/'extra.jsonl').open('w') as file:
        for count,rs in pool.map(extra,eps):
            n+=count
            for row in rs:file.write(json.dumps(row)+'\n')
            file.flush()
    (OUT/'extra_scan.json').write_text(json.dumps({'frames':n,'episodes':eps}))
