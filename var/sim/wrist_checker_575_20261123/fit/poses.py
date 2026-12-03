"""Build synchronized real images and rigid-mount FK for marked task phases."""
from boards import OUT,DATA,frame,stream
import os
os.environ.setdefault('MUJOCO_GL','osmesa')
import json
import csv
import cv2 as cv
import numpy as np
import pyarrow.parquet as pq
from pathlib import Path
from lerobot.grad_project.simulation.environment import SO101Environment

BASE=Path('var/sim/joint_wrist_bundle_fixedmasks_20261113/ep353')
CONF=json.loads((BASE/'config.json').read_text())
# Same scene and frame/command definitions for all conditions, including held-out episodes.
EPS=[353,384,427,372,451,525,574,117,352,0,78,196,156,274,313,402,476,549,39,145,235,378,464,500]
CHECK={372,451,525,574,117,352}
center=np.array(CONF['table']['target_center_m'][:2]) if 'table' in CONF else np.array([.26963528778157825,-.005268642601784295])
WORLD=np.array([[center[0]+a*.05, center[1]+b*.1,.0003] for a,b in [(-1,-1),(-1,1),(1,1),(1,-1)]])
def project(xyz,pos,rot,cam):
    p=(xyz-pos)@rot*np.array([1,-1,-1])
    xy=p[:,:2]/p[:,2:]
    f,cx,cy,k=cam; return xy*(1+k*(xy**2).sum(axis=1,keepdims=True))*f+[cx,cy]
def env():return SO101Environment(BASE/'scene.xml',CONF,False)
def main():
    folder=OUT/'poses';folder.mkdir(exist_ok=True);e=env();cid=e.id('camera','wrist');f=240/np.tan(np.deg2rad(e.model.cam_fovy[cid])/2)
    states=pq.read_table(DATA/'data/chunk-000/file-000.parquet',columns=['episode_index','frame_index','action','observation.state'],filters=[('episode_index','in',EPS)]).to_pandas()
    rows=[]
    for ep in EPS:
        d=states[states.episode_index==ep].sort_values('frame_index');a=np.stack(d['action']); obs=np.stack(d['observation.state'])
        edges=np.flatnonzero(np.diff(np.r_[False,a[:,-1]<10,False]))
        spans=[(i,j) for i,j in zip(edges[::2],edges[1::2]) if j-i>12 and np.median(obs[i:j,-1])>10]
        i,_=spans[0]
        table=Path('var/research/task1_paths_353_vs_120/cycles.csv') if ep<353 else Path('var/research/task2_paths_222_vs_120/cycles.csv')
        events=next(v for v in csv.DictReader(table.open()) if v['color']=='Red' and v['source']=='old' and int(v['ep'])==ep)
        j=int(events['event' if ep<353 else 'r']); transport=int(events['start' if ep<353 else 'h']); assert i<j
        
        c,s=stream(ep); thumbnails=[]
        for stage,n in [('start',0),('grasp',i),('carry',transport),('down',max(i,j-12)),('release',j),('retreat',min(len(d)-1,j+18))]:
            im=frame(ep,c,s,int(n));e.set_pose(obs[n]);pos=e.data.cam_xpos[cid].copy();rot=e.data.cam_xmat[cid].reshape(3,3).copy()
            uv=project(WORLD,pos,rot,(f,320,240,0));base=f'{ep}_{stage}';cv.imwrite(str(folder/(base+'.jpg')),im,[cv.IMWRITE_JPEG_QUALITY,98])
            rows.append(dict(ep=ep,stage=stage,frame=int(n),state=obs[n].tolist(),pos=pos.tolist(),rot=rot.tolist(),uv=uv.tolist()))
            # Overlay on a second copy with corner numbers A,B,C,D.
            sim=im.copy()
            for k,(x,y) in enumerate(uv):
                xy=(round(x),round(y));cv.circle(sim,xy,3,(0,155,255),-1);cv.putText(sim,'ABCD'[k],(xy[0]+4,xy[1]-4),0,.6,(10,90,245),2)
                cv.line(sim,xy,tuple(uv[(k+1)%4].round().astype(int)),(145,110,0),1,cv.LINE_AA)
            im=cv.resize(np.hstack([im,sim]),(512,192));cv.putText(im,base,(4,186),0,.48,(0,200,255),1);thumbnails.append(im)
        c.close(); cv.imwrite(str(folder/f'ep{ep}.jpg'),np.vstack(thumbnails))
    (folder/'poses.json').write_text(json.dumps(rows));print('rows',len(rows))
if __name__=='__main__':main()
