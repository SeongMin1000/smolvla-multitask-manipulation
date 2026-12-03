"""Physical-camera fits and paired held-episode image checks, no production writes."""
import json
from pathlib import Path
import cv2 as cv
import numpy as np
import mujoco
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from poses import OUT, BASE, WORLD, CHECK, project, env
from labels import tip
from lens import K
FITS={353,384,427}
def distort(uv,cam):
    f,cx,cy,k=cam;p=(uv-[cx,cy])/f
    return [cx,cy]+f*p*(1+k*np.sum(p*p,axis=1,keepdims=True))
def cam_frame(row,x):
    pos=np.array(row['pos']);rot=np.array(row['rot'])
    return pos+rot@(x[:3]*.001), rot@Rotation.from_rotvec(np.deg2rad(x[3:])).as_matrix()
def groups(row,cam,x):
    pos,rot=cam_frame(row,x);f,cx,cy,k=cam
    # Image lines are straight only in the undistorted image.
    uv0=project(WORLD,pos,rot,[f,cx,cy,0]);uv=distort(uv0,cam)
    items=[]
    for key,p in row['corners'].items():
        i='ABCD'.index(key);err=uv[i]-p;items.append(('corner',err,np.linalg.norm(err)))
    for key,pts in row['lines'].items():
        i,j=map('ABCD'.index,key); n=uv0[j]-uv0[i];n=n/np.linalg.norm(n); normal=np.array([-n[1],n[0]])
        pix=np.array(pts,float); rect=cv.undistortPoints(pix[:,None,:],K(f,cx,cy),np.array([k,0.,0.,0.,0.]),P=K(f,cx,cy))[:,0,:]
        signed=(rect-uv0[i])@normal;nearest=distort(rect-signed[:,None]*normal,cam)
        distance=np.linalg.norm(nearest-pix,axis=1);items.append(('edge',np.sign(signed)*distance,float(np.mean(distance))))
    return items
class Jaw:
    def __init__(self):
        self.e=env();self.renderer=mujoco.Renderer(self.e.model,480,640);e=self.e;self.cid=e.id('camera','wrist');self.pos=e.model.cam_pos[self.cid].copy();self.rot=Rotation.from_quat(e.model.cam_quat[self.cid][[1,2,3,0]]).as_matrix()
        self.geom=next(i for i in range(e.model.ngeom) if e.model.geom_type[i]==7 and e.model.geom_group[i]==2 and mujoco.mj_id2name(e.model,mujoco.mjtObj.mjOBJ_MESH,e.model.geom_dataid[i])=='wrist_roll_follower_so101_v1')
    def configure(self,cam,x):
        e=self.e;m=e.model;c=self.cid
        m.cam_pos[c]=self.pos+self.rot@(x[:3]*.001)
        m.cam_quat[c]=Rotation.from_matrix(self.rot@Rotation.from_rotvec(np.deg2rad(x[3:])).as_matrix()).as_quat()[[3,0,1,2]]
        m.cam_fovy[c]=np.rad2deg(2*np.arctan(240/cam[0]))
    def render(self,row,cam,x,depth=False):
        self.configure(cam,x);e=self.e;e.set_pose(row['state']);ren=self.renderer;ren.disable_depth_rendering();ren.enable_segmentation_rendering();ren.update_scene(e.data,camera='wrist')
        seg=ren.render();mask=(seg[:,:,0]==self.geom)&(seg[:,:,1]==mujoco.mjtObj.mjOBJ_GEOM)
        y,u=np.where(mask[:355,:430]); top=y.min();near=y<=top+3; px=np.median(u[near]); idx=np.argmin((u-px)**2+(y-top-1)**2)
        if depth:
            ren.disable_segmentation_rendering();ren.enable_depth_rendering();ren.update_scene(e.data,camera='wrist');dist=float(ren.render()[y[idx],u[idx]])
            return dist*np.array([(u[idx]-320)/cam[0],-(y[idx]-240)/cam[0],-1])
        pts=np.c_[u,y]+[cam[1]-320,cam[2]-240];points=distort(pts,cam);ymin=points[:,1].min();xx=np.median(points[points[:,1]<=ymin+3,0]);return np.array([xx,ymin])
def run(balanced=False):
    global FITS, CHECK
    if balanced:
        FITS={0,78,196,353,384,427};CHECK={156,274,313,402,476,549}
    poses=json.loads((OUT/'poses/poses.json').read_text());labels=json.loads((OUT/'task_labels.json').read_text());rows=[{**p,**l} for p,l in zip(poses,labels)];cams=json.loads((OUT/'lens_results.json').read_text())['configs'];rows=[r for r in rows if r['ep'] in FITS|CHECK]
    base=cams['current'];jaw=Jaw();zero=np.zeros(6)
    for r in rows:
        if r['tip'] and r['tip'][0]<190:r['tip']=None  # visually confirmed tape-contaminated detection
        r['anchor']=jaw.render(r,base,zero,True)
    def residual(x,cam,anchor):
        groups_res=[]
        for r in rows:
            if r['ep'] not in FITS or r['stage']=='retreat':continue
            for _,v,_ in groups(r,cam,x):groups_res.extend(v/np.sqrt(len(v)))
            if anchor and r['tip'] and r['stage'] in ('start','grasp','release'):
                p=np.array(r['pos'])+np.array(r['rot'])@r['anchor'];pp,rr=cam_frame(r,x)
                estimate=project(p[None,:],pp,rr,cam)[0];groups_res.extend((estimate-r['tip'])/np.sqrt(2))
        return np.r_[groups_res,x[:3]/8,x[3:]/3]
    def fit(cam,anchor):
        lim=np.array([25,25,25,10,10,10]);return least_squares(residual,zero,args=(cam,anchor),bounds=(-lim,lim),loss='soft_l1',f_scale=4).x
    configs={'current':(base,zero),'lens_only':(cams['lens'],zero),'mount_only':(base,fit(base,True)),'lens_mount':(cams['lens'],fit(cams['lens'],True)),'lens_goal_only':(cams['lens'],fit(cams['lens'],False)),'free_center_mount':(cams['free_center_sensitivity'],fit(cams['free_center_sensitivity'],True))}
    results=[]
    for key,(cam,x) in configs.items():
        for r in rows:
            g=groups(r,cam,x);jawxy=jaw.render(r,cam,x)
            results.append(dict(key=key,ep=r['ep'],split='check' if r['ep'] in CHECK else 'fit',stage=r['stage'],goal=float(np.mean([a[2] for a in g])) if g else None,tip=float(np.linalg.norm(jawxy-r['tip'])) if r['tip'] else None,predicted_tip=jawxy.tolist()))
    jaw.renderer.close()
    summarize={}
    for key in configs:
        summarize[key]={}
        for split in ['fit','check']:
            v=[r for r in results if r['key']==key and r['split']==split]
            for stage in ('start','grasp','carry','down','release'):
                for metric in ('goal','tip'):
                    z=[r[metric] for r in v if r['stage']==stage and r[metric] is not None]
                    if z:summarize[key][f'{split}_{stage}_{metric}']=[len(z),float(np.mean(z)),float(np.median(z))]
    (OUT/('paired_mount_results.json' if balanced else 'mount_results.json')).write_text(json.dumps(dict(configs={k:{'lens':c,'delta_mm_deg':x.tolist()} for k,(c,x) in configs.items()},fit_episodes=sorted(FITS),check_episodes=sorted(CHECK&{r['ep'] for r in rows}),summary=summarize,rows=results),indent=2,allow_nan=False))
    for key in configs:print(key,configs[key][1].round(2),{k:round(v[1],2) for k,v in summarize[key].items() if k.startswith('check') and ('goal' in k or 'grasp' in k or 'release' in k)})
if __name__=='__main__':
    import sys
    run('--balanced' in sys.argv)
