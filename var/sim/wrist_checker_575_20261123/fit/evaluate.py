from mount import *
import csv
from collections import defaultdict
def run():
    final_eps=[39,145,235,378,464,500]
    cfg=json.loads((OUT/'locked_config.json').read_text())
    assert not (set(final_eps)&set(cfg['fit_episodes']))
    lens=json.loads((OUT/'lens_results.json').read_text())
    assert not(set(final_eps)&set(lens['train_episodes']))
    poses=json.loads((OUT/'poses/poses.json').read_text()); labs=json.loads((OUT/'task_labels.json').read_text()); rows=[{**a,**b} for a,b in zip(poses,labs) if a['ep'] in final_eps]
    j=Jaw();results=[];gallery=[];tested=['current','mount_only','lens_mount','tip_locked_mount_only','tip_locked','free_center_mount']
    for r in rows:
        if r['tip'] and r['tip'][0]<190:r['tip']=None
        shot={'ep':r['ep'],'stage':r['stage'],'frame':r['frame'],'tip':r['tip'],'labels':list(r['corners'].values())+[p for v in r['lines'].values() for p in v],'candidates':{}}
        for key in tested:
            cam=cfg['configs'][key]['lens'];x=np.array(cfg['configs'][key]['delta_mm_deg']);pp,rr=cam_frame(r,x);lines=[]
            for a,b in zip(WORLD,np.roll(WORLD,-1,axis=0)):
                p=np.linspace(a,b,95);valid=(-(p-pp)@rr[:,2])>.015
                uv=project(p[valid],pp,rr,cam);lines.append(uv.round(1).tolist())
            tipxy=j.render(r,cam,x);g=groups(r,cam,x)
            row=dict(key=key,ep=r['ep'],stage=r['stage'],goal=float(np.mean([v[2] for v in g])) if g else None,tip=float(np.linalg.norm(tipxy-r['tip'])) if r['tip'] else None)
            results.append(row);shot['candidates'][key]={'tip':tipxy.round(1).tolist(),'lines':lines,'goalError':row['goal'],'tipError':row['tip']}
        gallery.append(shot)
    j.renderer.close()
    summary={}
    for k in tested:
        group=[r for r in results if r['key']==k];summary[k]={}
        for stage in ('start','grasp','carry','down','release','retreat'):
            for metric in ('goal','tip'):
                v=[r[metric] for r in group if r['stage']==stage and r[metric] is not None]
                if v:summary[k][stage+'_'+metric]={'n':len(v),'mean':float(np.mean(v)),'median':float(np.median(v))}
        print(k,{a:round(b['mean'],1) for a,b in summary[k].items() if a in ('start_goal','grasp_tip','carry_goal','down_goal','release_goal','release_tip')})
    with (OUT/'final_holdout.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=results[0].keys());w.writeheader();w.writerows(results)
    (OUT/'final_summary.json').write_text(json.dumps({'heldout':final_eps,'fit':cfg['fit_episodes'],'summary':summary},indent=2))
    viewer=(OUT/'viewer_template.html').read_text().replace('/*DATA*/[]',json.dumps(gallery,separators=(',',':'),allow_nan=False))
    (OUT.parent/'comparison.html').write_text(viewer)
if __name__=='__main__':run()
