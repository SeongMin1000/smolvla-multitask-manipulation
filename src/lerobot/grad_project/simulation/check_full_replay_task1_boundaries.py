"""Secondary Task1 boundary audit; preserve the predeclared strict results.

The project requirements allow up to2cm boundary crossing. Recompute extents
with identical action physics, and require exact agreement with saved traces.
No new layout, controller, camera, friction, or outcome-dependent tuning.
"""
import json

import numpy as np

from lerobot.grad_project.simulation.environment import SO101Environment
from lerobot.grad_project.simulation.full_expert_replay import BASE, COLORS, GOAL, OUT, save


def main():
    cases=json.loads((OUT/'cases.json').read_text())
    results=[]
    towers=[]
    for case in cases:
        ep=case['episode']
        trace=json.loads((OUT/f'ep{ep}_trace.json').read_text())
        env=SO101Environment(BASE/'ep353/scene.xml',json.loads((BASE/'ep353/config.json').read_text()),render=False)
        env.reset(case['state'],case['blocks'])
        extents=[]
        paths=[]
        max_diff=0.
        for row in trace:
            env.step(row['command'])
            max_diff=max(max_diff,float(np.max(np.abs(env.state()-np.array(row['state'])))))
            extent=[]
            for c in COLORS:
                gid=env.id('geom','block_'+c+'_geom')
                extent.append((np.abs(env.data.geom_xmat[gid].reshape(3,3))@env.model.geom_size[gid])[:2])
                max_diff=max(max_diff,float(np.max(np.abs(env.block_positions()[c]-row['blocks'][c]))))
            extents.append(extent)
            if case['task'] == 2:
                edges={c:[] for c in COLORS}
                for contact in env.data.contact[:env.data.ncon]:
                    if contact.dist > .0005:
                        continue
                    names=[env.mj.mj_id2name(env.model,env.mj.mjtObj.mjOBJ_GEOM,int(g)) for g in [contact.geom1,contact.geom2]]
                    pair=[c for c in COLORS if 'block_'+c+'_geom' in names]
                    if len(pair)!=2:
                        continue
                    below,above=sorted(pair,key=lambda c:row['blocks'][c][2])
                    delta=np.array(row['blocks'][above])-row['blocks'][below]
                    if .012<delta[2]<.028 and np.linalg.norm(delta[:2])<.025:
                        edges[below].append(above)
                valid={c for c in COLORS if not row['touching'][c] and min(row['tilt_deg'][c],180-row['tilt_deg'][c])<=15}
                chains=set()
                def extend(path):
                    chains.add(path)
                    for c in edges[path[-1]]:
                        if c in valid and c not in path:
                            extend((*path,c))
                for c in valid:
                    if row['table'][c] and np.all(np.abs(np.array(row['blocks'][c][:2])-GOAL)<[.05,.10]):
                        extend((c,))
                paths.append(chains)
        env.close()
        assert max_diff < 1e-9,(ep,max_diff)
        extents=np.array(extents)
        np.savez_compressed(OUT/f'ep{ep}_footprint_extents.npz',extents=extents)
        pos=np.array([[r['blocks'][c] for c in COLORS] for r in trace])
        if case['task']==2:
            best=0;first=None;final=[];counts={}
            for i,chains in enumerate(paths):
                counts={p:counts.get(p,0)+1 for p in chains}
                stable=[]
                for chain,count in counts.items():
                    if count<150:
                        continue
                    if np.max(np.ptp(pos[i-149:i+1][:,[COLORS.index(c) for c in chain]],axis=0))<.003:
                        stable.append(chain)
                        best=max(best,len(chain))
                        if len(chain)==5 and first is None:
                            first=(i+1)/30
                final=max(stable,key=len) if stable else []
            towers.append({'episode':ep,'best_stable_physical_tower':best,'final_stable_bottom_to_top':list(final),'full_five_verified_s':first,'exact_replay_max_difference':max_diff,
                           'definition':'Any-color contact-supported flat tower, base centre inside target, no finger contact,5s stability. Separately report ordered prefix from original metrics.'})
            print(ep,'physical tower',best,'final',final,flush=True)
            continue
        supported=np.array([[r['table'][c] and not r['touching'][c] for c in COLORS] for r in trace])
        flat=np.array([[min(r['tilt_deg'][c],180-r['tilt_deg'][c]) <=15 for c in COLORS] for r in trace])
        inside=np.all(np.abs(pos[:,:,:2]-GOAL)+extents <= np.array([.05,.10])+.02,axis=2)
        errors=np.array([[np.linalg.norm(pos[i,j,:2]-np.array(case['reference_blocks'][c]['position'][:2]))*1000 for j,c in enumerate(COLORS)] for i in range(len(trace))])
        best={k:0 for k in ['boundary_20mm','boundary_20mm_flat','slot_10mm','slot_15mm','slot_20mm']}
        times=dict.fromkeys(best)
        final={}
        for i in range(149,len(trace)):
            s=slice(i-149,i+1)
            stable=np.max(np.ptp(pos[s],axis=0),axis=1)<.003
            support=supported[s].all(0)&stable
            masks={'boundary_20mm':support&inside[s].all(0),
                   'boundary_20mm_flat':support&inside[s].all(0)&flat[s].all(0)}
            for threshold in [10,15,20]:
                masks[f'slot_{threshold}mm']=support&flat[s].all(0)&(errors[s]<=threshold).all(0)
            for k,mask in masks.items():
                best[k]=max(best[k],int(mask.sum()))
                if mask.all() and times[k] is None:
                    times[k]=(i+1)/30
                final[k]=mask.tolist()
        result={'episode':ep,'secondary_analysis':True,'exact_replay_max_difference':max_diff,
                'best_simultaneous_counts':best,'full_five_verified_s':times,'final_stable':final,
                'final_boundary_overhang_mm':{c:(np.abs(pos[-1,j,:2]-GOAL)+extents[-1,j]-[.05,.10]).clip(0).tolist() for j,c in enumerate(COLORS)},
                'definition':'Boundary crossing <=20mm based on oriented full block AABB; table support, no finger contact, <3mm motion range for5s. Flat variant requires tilt<=15deg. Slots use image-derived original endpoints without full-footprint restriction.'}
        for c,v in result['final_boundary_overhang_mm'].items():
            result['final_boundary_overhang_mm'][c]=[x*1000 for x in v]
        results.append(result)
        print(ep,best,flush=True)
    save(OUT/'task1_boundary_audit.json',results)
    save(OUT/'task2_tower_audit.json',towers)


if __name__=='__main__':
    main()
