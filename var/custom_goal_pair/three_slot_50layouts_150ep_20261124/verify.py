from collections import Counter,defaultdict
import csv,json,sys,subprocess
from pathlib import Path
import h5py,numpy as np,pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.grad_project.simulation.panda_three_slots import layouts,SLOTS,PROMPTS,CAMERAS
base=Path(sys.argv[1]);p=base/'lerobot';src=base/'train'
idx=json.loads((p/'meta/three_slot_layouts.json').read_text())
info=json.loads((p/'meta/info.json').read_text())
expected=int(sys.argv[2]); assert len(idx)==expected==info['total_episodes']
n_layouts=expected//3
ds=LeRobotDataset('local/panda_three_slots_150ep',root=p.resolve(),video_backend='pyav')
rates=Counter(e['task'] for e in idx); assert rates=={s:n_layouts for s in SLOTS}
epochs=sorted([r for f in sorted((p/'meta/episodes').glob('*/*.parquet')) for r in pq.read_table(f,columns=['episode_index','tasks','length','dataset_from_index','dataset_to_index','data/chunk_index','data/file_index']).to_pylist()],key=lambda r:r['episode_index'])
assert len(epochs)==len(idx)
groups=defaultdict(list);total=0; peak_mae=0.;n_checks=0; loaded={}; goalseen=set()
task_ids={r['task']:r['task_index'] for r in pq.read_table(p/'meta/tasks.parquet').to_pylist()}
assert sorted(task_ids)==sorted(PROMPTS.values())
for entry,ep in zip(idx, epochs,strict=True):
 i=entry['episode_index'];lid=entry['layout_id'];slot=entry['task'];groups[lid].append(slot)
 shard=p/'data'/f"chunk-{ep['data/chunk_index']:03}"/f"file-{ep['data/file_index']:03}.parquet"
 if shard not in loaded:
  loaded[shard]=pq.read_table(shard,columns=['episode_index','frame_index','task_index','timestamp','action','observation.state']).to_pandas()
 a=loaded[shard];a=a[a.episode_index==i]
 assert i==ep['episode_index'] and ep['tasks']==[PROMPTS[slot]] and len(a)==ep['length'] and a.task_index.eq(task_ids[PROMPTS[slot]]).all()
 assert ep['dataset_from_index']==total and ep['dataset_to_index']==total+len(a)
 assert np.array_equal(a.frame_index.to_numpy(),np.arange(len(a)))
 assert np.max(np.abs(a.timestamp.to_numpy()-np.arange(len(a))/20))<.0001
 with h5py.File(src/f'layout_{lid:05d}.h5') as f:
  rec=json.loads(f[slot].attrs['record']); g=f[slot]; goalseen.add(tuple(json.loads(f.attrs['layout'])['center']))
  assert len(a)==rec['steps'] and rec['success'] and rec['branch_frame']==entry['branch_frame']
  assert np.array_equal(np.stack(a.action),g['action'][:]) and np.array_equal(np.stack(a['observation.state']),g['state'][:])
  for j in [0,entry['branch_frame'],len(a)-1]:
   r=ds[total+j]
   assert r['task']==PROMPTS[slot] and np.array_equal(r['action'].numpy(),g['action'][j])
   for k,c in enumerate(CAMERAS,1):
    image=r[f'observation.images.camera{k}']
    assert list(image.shape)==[3,512,512]
    err=float(np.mean(np.abs(image.permute(1,2,0).numpy()*255-g[c][j])))
    assert err<2,(i,j,k,err)
    peak_mae=max(peak_mae,err);n_checks+=1
 total+=len(a)
assert len(groups)==len(goalseen)==n_layouts and all(v==list(SLOTS) for v in groups.values())
assert total==len(ds)==info['total_frames'] and info['fps']==20
assert not goalseen.intersection(l.center for _,l in layouts('eval',20200))
for key in ('camera1','camera2'):
 encoded=0
 for f in sorted((p/'videos'/('observation.images.'+key)).glob('*/*.mp4')):
  s=json.loads(subprocess.check_output(['ffprobe','-v','error','-select_streams','v:0','-show_entries','stream=width,height,r_frame_rate,nb_frames','-of','json',str(f)]))['streams'][0]
  assert [s['width'],s['height'],s['r_frame_rate']]==[512,512,'20/1']
  encoded+=int(s['nb_frames'])
 assert encoded==total
summary=dict(episodes=expected,layouts=n_layouts,frames=total,per_task=dict(rates),fps=20,resolution=[512,512],calculated_eval_coordinate_overlap=0,all_actions_and_states_match_raw=True,checked_camera_frames=n_checks,max_checked_image_mae_0_255=peak_mae)
print(json.dumps(summary,indent=2))
(base/'verification.tmp').write_text(json.dumps(summary,indent=2))
(base/'verification.tmp').replace(base/'verification.json')
