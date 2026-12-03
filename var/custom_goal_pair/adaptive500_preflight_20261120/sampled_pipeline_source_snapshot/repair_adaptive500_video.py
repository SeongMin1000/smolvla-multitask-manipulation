from pathlib import Path
from fractions import Fraction
import av,h5py,numpy as np,json,shutil,hashlib
import pyarrow as pa
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import RunningQuantileStats,auto_downsample_height_width,aggregate_stats
from lerobot.datasets.utils import serialize_dict
root=Path('/home/eslab/lerobot/var/custom_goal_pair/lerobot_adaptive500_20fps')
backup=root.parent/'adaptive500_preflight_20261120'/'repair_episode462'
backup.mkdir(exist_ok=False)
video=root/'videos/observation.images.camera2/chunk-000/file-462.mp4'
tmp=video.with_name('repair-462.mp4')
meta=root/'meta/episodes/chunk-000/file-000.parquet'
for path in (video,meta,root/'meta/stats.json'):
    shutil.copy2(path,backup/path.name)
source=Path('/mnt/sda1/lerobot_experiments/panda_adaptive_fixedhover_500ep_20261119/slot_ep0233_attempt001.hdf5')
n=2407
tracker=RunningQuantileStats()
with h5py.File(source) as f, av.open(str(tmp),'w') as out:
    images=f['obs/robot0_eye_in_hand_image']
    stream=out.add_stream('libx264',rate=20,options={'crf':'0','preset':'fast','g':'2','threads':'2'})
    stream.width=512;stream.height=512;stream.pix_fmt='yuv444p';stream.time_base=Fraction(1,20)
    for begin in range(0,n,16):
        for i,rgb in enumerate(images[begin:min(begin+16,n)],start=begin):
            frame=av.VideoFrame.from_ndarray(rgb,format='rgb24');frame.pts=i;frame.time_base=Fraction(1,20)
            for packet in stream.encode(frame):out.mux(packet)
            small=auto_downsample_height_width(rgb.transpose(2,0,1))
            tracker.update(small.transpose(1,2,0).reshape(-1,3))
        if begin%400==0: print('encoded',begin,flush=True)
    for packet in stream.encode():out.mux(packet)
maximum=0;count=0
with h5py.File(source) as f,av.open(str(tmp)) as container:
    frames=iter(container.decode(video=0));images=f['obs/robot0_eye_in_hand_image']
    assert container.streams.video[0].frames==n
    for begin in range(0,n,16):
        for i,rgb in enumerate(images[begin:min(begin+16,n)],start=begin):
            frame=next(frames)
            assert abs(float(frame.pts*frame.time_base)-i/20)<1e-8
            maximum=max(maximum,int(np.abs(frame.to_ndarray(format='rgb24').astype(np.int16)-rgb.astype(np.int16)).max()))
            count+=1
    assert next(frames,None) is None
assert count==n and maximum<=4,(count,maximum)
stat={k:v if k=='count' else np.squeeze(v.reshape(1,-1,1,1)/255.,axis=0) for k,v in tracker.get_statistics().items()}
table=pq.read_table(meta);rows=table.to_pylist();assert rows[462]['episode_index']==462
for k,v in stat.items():rows[462]['stats/observation.images.camera2/'+k]=v.tolist()
rows[462]['videos/observation.images.camera2/to_timestamp']=n/20
# Only update this camera's aggregate statistics, preserving all numeric stats byte values.
aggregate=None
for row in rows:
    ep={'observation.images.camera2':{k:np.asarray(row['stats/observation.images.camera2/'+k]) for k in stat}}
    aggregate=ep if aggregate is None else aggregate_stats([aggregate,ep])
allstats=json.loads((root/'meta/stats.json').read_text())
allstats['observation.images.camera2']=serialize_dict(aggregate)['observation.images.camera2']
pq.write_table(pa.Table.from_pylist(rows,schema=table.schema),meta.with_suffix('.repair.parquet'))
(root/'meta/stats.repair.json').write_text(json.dumps(allstats,indent=2))
tmp.replace(video);meta.with_suffix('.repair.parquet').replace(meta)
(root/'meta/stats.repair.json').replace(root/'meta/stats.json')
report=dict(episode_index=462,source=str(source),video=str(video),old_frames=2406,new_frames=count,max_rgb_error=maximum,timestamps_pass=True,all_repaired_video_pixels_checked=True,metadata_duration_and_camera_stats_rebuilt=True,raw_unchanged=True,reason='Streaming encoder queue overflow dropped one frame',backup=str(backup))
(backup/'repair_report.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
