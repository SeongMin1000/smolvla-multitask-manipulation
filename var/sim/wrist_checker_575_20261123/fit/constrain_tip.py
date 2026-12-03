"""Exploratory refinement, target the median fingertip in training cameras as a hard mounting constraint."""
from mount import *
def run():
    import sys
    d=json.loads((OUT/'paired_mount_results.json').read_text());fit=set(d['fit_episodes']); poses=json.loads((OUT/'poses/poses.json').read_text()); labs=json.loads((OUT/'task_labels.json').read_text()); rows=[{**r,**q} for r,q in zip(poses,labs)];cam=d['configs']['lens_mount']['lens'];current=d['configs']['current']['lens'];j=Jaw();zero=np.zeros(6)
    tr=[r for r in rows if r['ep'] in fit];measured=[r for r in tr if r['stage'] in ('grasp','release','start') and r['tip'] and r['tip'][0]>=190]
    # Equal weight for each calibration episode, independent of how many visible tips it contains.
    target=np.median([np.median([r['tip'] for r in measured if r['ep']==e],axis=0) for e in sorted(fit)],axis=0)
    anchor=np.median([j.render(r,current,zero,True) for r in measured],axis=0)
    def fit_with_lens(cam):
        f,cx,cy,k=cam
        rect=cv.undistortPoints(np.array(target,float).reshape(1,1,2),K(f,cx,cy),np.array([k,0.,0.,0.,0.])).ravel()
        ray=np.array([rect[0],-rect[1],-1]);rot0=Rotation.identity()
        def xform(y):
            rot=Rotation.from_rotvec(np.deg2rad(y[1:]));p=anchor-rot.apply(ray*(-anchor[2]+y[0]*.001))
            return np.r_[p*1000,y[1:]]
        def res(y):
            x=xform(y);rr=[]
            for r in tr:
                if r['stage']=='retreat':continue
                for _,z,_ in groups(r,cam,x):rr.extend(z/np.sqrt(len(z)))
            return np.r_[rr,x[:3]/8,x[3:]/3]
        return xform(least_squares(res,np.zeros(4),bounds=([-20,-8,-8,-8],[20,8,8,8]),loss='soft_l1',f_scale=4).x)
    for key,cc in [('tip_locked',cam),('tip_locked_mount_only',current)]:
        x=fit_with_lens(cc);d['configs'][key]={'lens':cc,'delta_mm_deg':x.tolist()};print(key,x)
    d['tip_training_median']=target.tolist();d['tip_anchor_m']=anchor.tolist()
    (OUT/'locked_config.json').write_text(json.dumps({k:d[k] for k in ('configs','fit_episodes','tip_training_median','tip_anchor_m')},indent=2))
    j.renderer.close()
if __name__=='__main__':run()
