from boards import OUT,frame,stream,HELD
from poses import env
import cv2 as cv
import numpy as np
import json

def K(f,cx=320,cy=240):
    return np.array([[f,0,cx],[0,f,cy],[0,0,1]],float)
def inputs(r):
    o=np.array(r['grid'],np.float32); return np.c_[o,np.zeros(len(o),np.float32)],np.array(r['uv'],np.float32)
def fit(rows,baseline,free=False):
    pair=[inputs(r) for r in rows]
    flags=cv.CALIB_USE_INTRINSIC_GUESS|cv.CALIB_FIX_ASPECT_RATIO|cv.CALIB_ZERO_TANGENT_DIST|cv.CALIB_FIX_K2|cv.CALIB_FIX_K3|cv.CALIB_USE_LU
    if not free:flags|=cv.CALIB_FIX_PRINCIPAL_POINT
    err,k,d,_,_=cv.calibrateCamera([v[0] for v in pair],[v[1] for v in pair],(640,480),K(baseline),np.zeros(5),flags=flags,criteria=(3,70,1e-8))
    return [float(k[0,0]),float(k[0,2]),float(k[1,2]),float(d.ravel()[0])]
def verify(r,params):
    obj,uv=inputs(r); keep=((obj[:,0]+2*obj[:,1]).astype(int)%3)!=0
    cam=K(*params[:3]);dist=np.array([params[3],0.,0.,0.,0.]); ok,rot,trans=cv.solvePnP(obj[keep],uv[keep],cam,dist,flags=cv.SOLVEPNP_ITERATIVE)
    if not ok or trans[2]<0:raise ValueError('Planar pose failed')
    uv2=cv.projectPoints(obj[~keep],rot,trans,cam,dist)[0][:,0]
    return float(np.mean(np.linalg.norm(uv[~keep]-uv2,axis=1)))
def run():
    allrows={}
    for name in ('boards','extra'):
        for line in (OUT/(name+'.jsonl')).read_text().splitlines():
            r=json.loads(line);allrows[(r['ep'],r['frame'])]=r
    # Cap nearby views from one episode; prefer more corners. This rule uses no estimated lens.
    rows=[]
    for r in sorted(allrows.values(),key=lambda r:-len(r['uv'])):
        if not any(a['ep']==r['ep'] and abs(a['frame']-r['frame'])<=30 for a in rows):rows.append(r)
    train=[r for r in rows if r['ep'] not in HELD and r['ep']%5!=1]
    check=[r for r in rows if r not in train]
    e=env();f0=float(240/np.tan(np.deg2rad(e.model.cam_fovy[e.id('camera','wrist')])/2))
    base=[f0,320.,240.,0.];proposed=fit(train,f0)
    configs={'current':base,'lens':proposed,'free_center_sensitivity':fit(train,f0,True)}
    # Check sensitivity to entire episodes, without tuning on withheld images.
    fold=[fit([r for r in train if r['ep']%3!=i],f0) for i in range(3)]
    errors=[{'ep':r['ep'],'frame':r['frame'],'n':len(r['uv']),**{k:verify(r,p) for k,p in configs.items()}} for r in check]
    tiles=[]
    for r in rows:
        c,s=stream(r['ep']);im=frame(r['ep'],c,s,r['frame']);c.close()
        for u in r['uv']:cv.circle(im,tuple(np.rint(u).astype(int)),3,(0,230,50),-1)
        im=cv.resize(im,(192,144));cv.putText(im,f"{r['ep']}:{r['frame']}  n={len(r['uv'])}",(3,136),0,.42,(10,245,255),1)
        tiles.append(im)
    blank=np.zeros_like(tiles[0]); tiles += [blank]*((-len(tiles))%6)
    cv.imwrite(str(OUT/'checker_review.jpg'),np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,len(tiles),6)]))
    res=dict(configs=configs,raw_detected=len(allrows),retained=len(rows),train_frames=len(train),check_frames=len(check),train_episodes=sorted({r['ep'] for r in train}),check_episodes=sorted({r['ep'] for r in check}),coverage_y=np.percentile(np.concatenate([np.array(r['uv'])[:,1] for r in train]),[0,25,50,75,100]).tolist(),fold_train=fold,errors=errors)
    print({k:v for k,v in res.items() if k not in ['errors','train_episodes','check_episodes']},flush=True)
    print({k:np.median([x[k] for x in errors]) for k in configs},flush=True)
    (OUT/'lens_results.json').write_text(json.dumps(res,indent=2))
if __name__=='__main__':run()
