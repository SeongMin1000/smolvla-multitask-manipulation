"""Mine partial, unit-spaced checker lattices in real wrist frames. No scene writes."""
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor
import json
import av
import cv2 as cv
import numpy as np
from scipy.spatial import cKDTree
import pyarrow.parquet as pq

OUT = Path(__file__).resolve().parent
DATA = Path('/mnt/sda1/lerobot_experiments/865_original_task2_data_20261017')
KEY = 'videos/observation.images.wrist'
COLS = ['episode_index','length',KEY+'/chunk_index',KEY+'/file_index',KEY+'/from_timestamp']
META = {r['episode_index']:r for r in pq.read_table(DATA/'meta/episodes/chunk-000/file-000.parquet', columns=COLS).to_pylist()}
cv.setNumThreads(1)
A = np.arange(24)*2*np.pi/24
GRID = np.array([(x,y) for x in range(-12,13) for y in range(-12,13)], np.float32)
UNIT = np.array([[0,0],[1,0],[1,1],[0,1]], np.float32)
HELD = {48, 117, 176, 352, 372, 400, 451, 525, 574}

def stream(ep):
    r=META[ep]
    c=av.open(str(DATA/KEY/f"chunk-{r[KEY+'/chunk_index']:03d}"/f"file-{r[KEY+'/file_index']:03d}.mp4"))
    s=c.streams.video[0]; s.thread_type='SLICE'; s.codec_context.thread_count=1
    return c,s

def frame(ep,c,s,f):
    t=round((META[ep][KEY+'/from_timestamp']+f/30)/float(s.time_base))
    c.seek(t,stream=s); v=next(i for i in c.decode(s) if i.pts>=t)
    assert abs(v.pts-t)<=1
    return v.to_ndarray(format='bgr24')

def saddles(g):
    raw=cv.goodFeaturesToTrack(g,350,.017,5,blockSize=5)
    if raw is None:return np.empty((0,2),np.float32)
    p=raw.reshape(-1,2);p=p[(p[:,0]>9)&(p[:,1]>9)&(p[:,0]<630)&(p[:,1]<470)].copy()
    if not len(p):return p
    cv.cornerSubPix(g,p,(4,4),(-1,-1),(3,25,.02))
    for radius in (4.5,8):
        ring=p[:,None,:]+radius*np.array([np.cos(A),np.sin(A)]).T
        u,v=ring.round().astype(int).transpose(2,0,1); vals=g[v.clip(0,479),u.clip(0,639)].astype(float)
        ft=abs(np.fft.rfft(vals-vals.mean(1,keepdims=True),axis=1))
        passed=(ft[:,2]>280)&(ft[:,2]>1.4*ft[:,1])&(np.mean(abs(vals-np.roll(vals,12,axis=1)),axis=1)<54)
        p=p[passed]
    return p

def detect(im):
    g=cv.cvtColor(im,cv.COLOR_BGR2GRAY); p=saddles(g)
    if len(p)<12:return
    tree=cKDTree(p); best=None
    binary=cv.inRange(g,0,83)
    for contour in cv.findContours(cv.erode(binary,np.ones((3,3),np.uint8)),cv.RETR_LIST,cv.CHAIN_APPROX_SIMPLE)[0]:
        ar=cv.contourArea(contour)
        if not 55<ar<12500:continue
        q=cv.approxPolyDP(contour,.04*cv.arcLength(contour,True),True)
        if len(q)!=4 or not cv.isContourConvex(q): continue
        ds,ids=tree.query(q[:,0,:]); 
        if max(ds)>9 or len(set(ids))!=4:continue
        corners=p[ids]; lens=np.linalg.norm(corners-np.roll(corners,1,axis=0),axis=1)
        if min(lens)<9 or max(lens)/min(lens)>3.8:continue
        h=cv.getPerspectiveTransform(UNIT,corners.astype('float32'))
        for tol in (5.,3.2,2.4):
            uv=cv.perspectiveTransform(GRID[:,None,:],h)[:,0,:]
            distances,ids=tree.query(uv); ok=distances<min(tol,.18*min(lens))
            idx=np.flatnonzero(ok)
            if len(idx)<10:break
            unique=np.unique(ids[idx],return_index=True)[1];idx=idx[unique]
            obj=GRID[idx]; img=p[ids[idx]]
            # A single contiguous patch, so extrapolated points on a different board or tape cannot enter.
            points={tuple(o):i for i,o in enumerate(obj)}; frontier=[(0,0)]; component=set()
            while frontier:
                u=frontier.pop()
                if u in component or u not in points:continue
                component.add(u); a,b=u;frontier.extend([(a+1,b),(a-1,b),(a,b+1),(a,b-1)])
            take=[points[o] for o in sorted(component)]
            if len(take)<10:break
            obj,img=obj[take],img[take]; h,_=cv.findHomography(obj,img,0)
            if h is None:break
        else:
            if len(obj)<12 or min(np.ptp(obj,axis=0))<2: continue
            # Verify alternating bright/dark cell centres over complete cells.
            dots={tuple(o) for o in obj}; cs=[(a+.5,b+.5,(int(a+b)%2)) for a,b in dots if {(a+1,b),(a,b+1),(a+1,b+1)}<=dots]
            if len(cs)<5:continue
            cs=np.array(cs); uv=cv.perspectiveTransform(cs[:,:2].astype('float32')[:,None,:],h)[:,0,:].round().astype(int)
            if np.any((uv<0)|(uv>=[640,480])):continue
            vv=g[uv[:,1],uv[:,0]]; lo=vv[cs[:,2]==0];hi=vv[cs[:,2]==1]
            if min(len(lo),len(hi))<2 or abs(float(np.median(hi))-np.median(lo))<75:continue
            if best is None or len(obj)>len(best[0]):best=(obj.copy(),img.copy())
    return best

def episode(ep):
    c,s=stream(ep); length=META[ep]['length']
    frames=sorted(set([round(a*(length-1)) for a in np.linspace(.02,.98,11)]+list(range(265,496,17))))
    out=[]
    try:
        for n in frames:
            if n>=length:continue
            im=frame(ep,c,s,n); found=detect(im)
            if found is None:continue
            obj,img=found;out.append(dict(ep=ep,frame=n,grid=obj.tolist(),uv=img.tolist()))
    finally:c.close()
    return out

if __name__=='__main__':
    eps=sorted(set(np.linspace(0,352,24,dtype=int).tolist()+np.linspace(353,574,42,dtype=int).tolist()+[398,450,483,510,550]+list(HELD)))
    with ThreadPoolExecutor(max_workers=6) as pool, (OUT/'boards.jsonl').open('w') as f:
        for ep,recs in zip(eps,pool.map(episode,eps)):
            for r in recs:f.write(json.dumps(r)+'\n')
            f.flush()
    (OUT/'scan.json').write_text(json.dumps({'episodes':eps,'frames':sum(len(set([round(a*(META[e]['length']-1)) for a in np.linspace(.02,.98,11)]+list(range(265,496,17)))) for e in eps),'image':[640,480],'rate_hz':30,'detector':'single connected checker lattice, square colour parity, per-frame lattice origin is arbitrary'}))
