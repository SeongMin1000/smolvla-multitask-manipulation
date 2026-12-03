from extract_frames import ROOT, meta, worker, ProcessPoolExecutor
groups={}
for ep in range(575):
 row=meta.loc[ep];pre='videos/observation.images.top/'
 vid=ROOT/'videos/observation.images.top'/f"chunk-{int(row[pre+'chunk_index']):03}"/f"file-{int(row[pre+'file_index']):03}.mp4"
 groups.setdefault(vid,[]).append((round(row[pre+'from_timestamp']*30)+int(row.length)-1,ep,'final'))
if __name__=='__main__':
 with ProcessPoolExecutor(6) as pool:list(pool.map(worker,groups.items()))
