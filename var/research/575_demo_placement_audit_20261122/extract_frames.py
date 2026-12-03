from pathlib import Path
import json, av, cv2, pyarrow.parquet as pq
from concurrent.futures import ProcessPoolExecutor
import numpy as np
ROOT=next(Path('eslab1234').glob('*755*')); OUT=Path('/tmp/audit575_frames')
meta=pq.read_table(ROOT/'meta/episodes').to_pandas().set_index('episode_index')
ann=json.load(open(ROOT/'meta/rwfm_learn_segments.json'))['episodes']
def worker(item):
 path,requests=item
 with av.open(str(path)) as cont:
  stream=cont.streams.video[0]; codec=av.CodecContext.create('libdav1d','r'); codec.thread_count=2
  for frame,ep,c in sorted(requests):
   dest=OUT/f'{ep:03}_{c}.jpg'
   if dest.exists(): continue
   stamp=round(frame/30/float(stream.time_base))
   cont.seek(stamp,stream=stream); codec.flush_buffers()
   for packet in cont.demux(stream):
    got=False
    for im in codec.decode(packet):
     if im.pts is None: continue
     n=round(float(stream.time_base)*im.pts*30)
     if n>=frame:
      assert n==frame,(ep,c,n,frame)
      cv2.imwrite(str(dest),im.to_ndarray(format='bgr24'),[cv2.IMWRITE_JPEG_QUALITY,92]);got=True;break
    if got: break
   assert dest.is_file(),(ep,c)
 return path.name
if __name__=='__main__':
 groups={}
 for ep in range(575):
  row=meta.loc[ep]; pre='videos/observation.images.top/'
  path=ROOT/'videos/observation.images.top'/f"chunk-{int(row[pre+'chunk_index']):03}"/f"file-{int(row[pre+'file_index']):03}.mp4"
  for cy in ann[str(ep)]['cycles']:
   groups.setdefault(path,[]).append((round(row[pre+'from_timestamp']*30)+min(cy['mask_end_frame'],int(row.length)-1),ep,cy['cycle_index']))
 with ProcessPoolExecutor(6) as pool:
  for p in pool.map(worker,groups.items()):print(p,flush=True)
