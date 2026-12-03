"""Pair the archived final-test results; keep new contact observations as separate columns."""
import csv
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean, median

AUDIT=Path(__file__).resolve().parent
DATA=Path('var/custom_goal_pair')
site=Path('var/sim/so101_replay_grasp_audit_20261123/site/three-slot-30k')
out=site/'postgrasp'
runs={'vanilla':DATA/'three_slot_off_30000','corl':DATA/'three_slot_25layouts_75ep_20261123/goal_xy_experiment/model'}
extra_path=out/'counterparts.json'
extra_films=json.loads(extra_path.read_text()) if extra_path.exists() else {}
records={}
traces={}
for arm,root in runs.items():
    with (root/'final_test/episodes.csv').open() as f:records[arm]={(int(r['layout_id']),r['task']):r for r in csv.DictReader(f)}
    assert len(records[arm])==75
    traces[arm]=json.loads((AUDIT/(arm+'_replay.json')).read_text())
    assert len(traces[arm])==29
assert records['corl'].keys()==records['vanilla'].keys()
pairs=[]
for (i,task),row in records['vanilla'].items():
    pair={'id':f'{i:02}-{task}','layout':i,'task':task}
    match=records['corl'][i,task]
    assert all(row[k]==match[k] for k in ['initial_sha256','center','target_xy','seed','spawn'])
    for arm in runs:
        r=records[arm][i,task]
        x,y,z=json.loads(r['final_xyz'])
        tx,ty=json.loads(r['target_xy'])
        cx,cy=json.loads(r['center'])
        dx,dy=1000*(x-tx),1000*(y-ty)
        trace=traces[arm].get(pair['id'])
        item=dict(xy_mm=float(r['xy_error_mm']),dx_mm=dx,dy_mm=dy,
                  center_outside_slot=max(abs(dx),abs(dy))>37.5,
                  center_outside_region=abs(x-cx)>.0375 or abs(y-cy)>.1175,
                  lifted=r['lifted']=='True', placed=r['placed']=='True', complete=r['success']=='True',
                  original_label=r['failure'] or 'success',clip=None,trace=trace)
        if arm=='corl':
            media=site/'corl-failures'/'media'/(pair['id']+'.mp4')
            if media.is_file():item['clip']=os.path.relpath(media,out)
            audit_path=runs[arm].parent/'failure_video_audit.json'
            if pair['id'] in extra_films:
                extra_clip='media/'+pair['id']+'.mp4'
                assert (out/extra_clip).is_file()
                item.update(clip=extra_clip,movie_label=extra_films[pair['id']]['failure'] or 'success')
            if trace:
                movie=json.loads(audit_path.read_text())[pair['id']]
                item['movie_label']=movie['failure'] or 'success'
        else:
            directory=site/('failures' if not item['complete'] else 'success')
            manifest=directory/f'{i:02}_{task}.json'
            if manifest.is_file():
                filmed=json.loads(manifest.read_text())
                assert filmed['initial_match']
                media=(directory/filmed['src']).resolve()
                if media.is_file():
                    item['clip']=os.path.relpath(media,out.resolve())
                    item['movie_label']='success' if filmed['success'] else filmed.get('failure') or 'return_failed'
        pair[arm]=item
    pairs.append(pair)
(out/'data.js').write_text('window.pairs = '+json.dumps(pairs,ensure_ascii=False)+';\n')
columns=['xy_mm','dx_mm','dy_mm','center_outside_slot','center_outside_region','lifted','placed','complete','original_label']
with (out/'paired.csv').open('w',newline='') as f:
    extra=['replay_label','replay_end_delta_mm','replay_overhang_mm','replay_outer_overhang_mm','replay_gripper_contact','replay_table_contact','replay_first_touch_xy_mm','replay_first_touch_overhang_mm']
    writer=csv.writer(f);writer.writerow(['layout_id','task','seed']+[f'{arm}_{k}' for arm in runs for k in columns+extra])
    for pair in pairs:
        vals=[pair['layout'],pair['task'],records['corl'][pair['layout'],pair['task']]['seed']]
        for arm in runs:
            m=pair[arm];tr=m['trace'];vals.extend(m[k] for k in columns)
            vals.extend([tr['replay_failure'] or 'success',tr['original_displacement_mm'],tr['end']['overhang_mm'],tr['end']['outer_overhang_mm'],tr['end']['gripper_touch'],tr['end']['table_support'],
                         (tr['touchdown'] or {}).get('xy_mm'),(tr['touchdown'] or {}).get('overhang_mm')] if tr else ['']*len(extra))
        writer.writerow(vals)
summary={}
for arm in runs:
    rows=[p[arm] for p in pairs];miss=[r for r in rows if not r['placed']]
    tr=[r['trace'] for r in miss]
    outlabels=[r for r in miss if r['original_label']=='outside_or_crosses_border']
    contact=[r for r in miss if r['original_label']=='not_released_or_unsupported']
    metrics=dict(all_average=mean(r['xy_mm'] for r in rows),failed_average=mean(r['xy_mm'] for r in miss),
                 failed_median=median(r['xy_mm'] for r in miss),failed_ge20=sum(r['xy_mm']>=20 for r in miss),
                 failed_center_out=sum(r['center_outside_slot'] for r in miss),failed_region_center_out=sum(r['center_outside_region'] for r in miss),
                 replay_over_slot=sum(a['end']['overhang_mm']>0 for a in tr),
                 replay_over_region=sum(a['end']['outer_overhang_mm']>0 for a in tr),
                 replay_over_slot_among_orig_contact=sum(r['trace']['end']['overhang_mm']>0 for r in contact),
                 replay_end_contact_counts=dict(Counter(str((a['end']['gripper_touch'],a['end']['table_support'])) for a in tr)),
                 replay_touchdown_count=sum(a['touchdown'] is not None for a in tr),
                 replay_touchdown_out=sum(a['touchdown'] is not None and a['touchdown']['overhang_mm']>0 for a in tr),
                 replay_label_changes={k:(a['orig_failure'],a['replay_failure']) for k,a in traces[arm].items() if a['orig_failure']!=a['replay_failure']},
                 replay_max_shift=max(a['original_displacement_mm'] for a in traces[arm].values()),
                 replay_past_outer_tape=sum(a['end']['outer_overhang_mm']>5 for a in tr),
                 replay_past_slot_tape=sum(a['end']['overhang_mm']>5 for a in tr),
                 replay_median_overhang=median(a['end']['overhang_mm'] for a in tr),
                 replay_overhang_gt10=sum(a['end']['overhang_mm']>=10 for a in tr))
    summary[arm]=metrics
    print(arm,json.dumps(metrics))
(AUDIT/'summary.json').write_text(json.dumps(summary,indent=2))
# Expose the independent geometry measurement alongside the original video's episode.
(site/'corl-failures'/'placement.js').write_text('window.placement = '+json.dumps({p['id']:{'replay':p['corl']['trace']['end']['overhang_mm'],'outer':p['corl']['trace']['end']['outer_overhang_mm'],'centerOutside':p['corl']['center_outside_slot'],'vanilla':p['vanilla']['xy_mm'],'corl':p['corl']['xy_mm']} for p in pairs if p['corl']['trace']})+';\n')
