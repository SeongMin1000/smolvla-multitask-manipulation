"""Measure target corners/edges and the visible left fingertip from real images only."""
from poses import OUT
import cv2 as cv
import numpy as np
import json
from scipy.spatial import cKDTree

# Half-resolution approximate inner corners in A,B,D order. Refine each on the original.
START={353:[(256,115),(55,66),(267,27)],384:[(241,115),(39,75),(246,32)],427:[(241,115),(39,75),(245,32)],372:[(252,128),(57,83),(260,47)],451:[(248,121),(48,81),(252,40)],525:[(254,123),(55,74),(263,39)],574:[(250,128),(55,83),(258,48)],117:[(237,95),(30,57),(241,9)],352:[(235,116),(31,83),(237,32)]}
START.update({0:[(233,114),(31,86),(233,32)],78:[(241,92),(33,56),(245,5)],196:[(236,102),(32,69),(238,22)],156:[(241,94),(31,57),(243,7)],274:[(243,82),(31,46),None],313:[(232,94),(16,61),None],402:[(242,116),(40,76),(246,33)],476:[None,(50,82),(257,40)],549:[(257,119),(55,71),(266,35)]})
START.update({39:[(235,106),(32,74),None],145:[(234,106),(32,73),(236,26)],235:[(241,101),(39,65),(245,19)],378:[(246,108),(40,65),(251,23)],464:[(254,126),(56,81),(261,45)],500:[(256,121),(55,75),(263,39)]})
def tip(mask):
    n,lab,stats,_=cv.connectedComponentsWithStats(mask.astype('uint8'));leg=[i for i in range(1,n) if np.any(lab[-3:,:210]==i) and stats[i,cv.CC_STAT_AREA]>2500]
    if not leg:return None
    main=lab==max(leg,key=lambda i:stats[i,cv.CC_STAT_AREA]);y,x=np.where(main[:350,:410])
    if not len(y):return None
    top=np.min(y);t=np.median(x[y<=top+3])
    return [float(t),float(top)] if 90<t<385 and 50<top<260 else None
def line(im,kind,ep,stage):
    # Known clean background side and dark tape side of each *inner* edge.
    if kind=='bottom': horizontal=True;coords=range(270,576,9);lo,hi=335,468;direction=1
    elif kind=='left':horizontal=False;coords=range(32,146,5);lo,hi=16,250;direction=-1
    elif kind=='t1left':
        horizontal=False
        if ep==352:coords=range(378,468,5);lo,hi=250,330
        elif ep==117:coords=range(38,135,5);lo,hi=130,220
        else:coords=range(70,137,5);lo,hi=60,(245 if ep==39 else 221)
        direction=-1
    elif kind=='t1top':
        horizontal=True;coords=range(197,258,5) if ep==117 else range(566,621,5);lo,hi=4,87;direction=-1
    hsv=cv.cvtColor(im,cv.COLOR_BGR2HSV);g=cv.GaussianBlur(cv.cvtColor(im,cv.COLOR_BGR2GRAY),(3,3),0).astype(float)
    hits=[]
    for c in coords:
        strip=g[:,c] if horizontal else g[c];s=hsv[:,c,1] if horizontal else hsv[c,:,1]
        pos=np.arange(lo,hi); light=pos-direction*5;dark=pos+direction*5
        usable=(strip[light]>145)&(s[light]<90)&(strip[dark]<81)&((strip[light]-strip[dark])>82)
        if not usable.any():continue
        strength=strip[pos-direction]-strip[pos+direction]; i=pos[np.argmax(np.where(usable,strength,-1))]
        if strength[i-lo]<12:continue
        hits.append([c,i] if horizontal else [i,c])
    if len(hits)<6:return []
    xy=np.array(hits);a,b=xy.T if horizontal else xy[:,::-1].T
    # Reject isolated block/texture edges at a different intercept. Cap slope to the appearance-checked range.
    slopes=[(b[j]-b[i])/(a[j]-a[i]) for i in range(len(a)) for j in range(i+1,len(a)) if a[j]-a[i]>12]
    if not slopes:return []
    m=np.median(slopes)
    if abs(m)>.36:return []
    inside=abs(b-m*a-np.median(b-m*a))<3
    if inside.sum()<6 or np.ptp(a[inside])<25:return []
    return xy[inside][np.linspace(0,inside.sum()-1,min(12,inside.sum()),dtype=int)].tolist()
def run():
    rows=json.loads((OUT/'poses/poses.json').read_text()); result=[]; tiles=[]
    for r in rows:
        ep,stage=r['ep'],r['stage'];im=cv.imread(str(OUT/'poses'/f'{ep}_{stage}.jpg'));hsv=cv.cvtColor(im,cv.COLOR_BGR2HSV);g=cv.cvtColor(im,cv.COLOR_BGR2GRAY)
        jaw=tip((hsv[:,:,0]>=111)&(hsv[:,:,0]<=148)&(hsv[:,:,1]>62)&(hsv[:,:,2]>42));corners={};lines={}
        if stage=='start':
            pts=cv.goodFeaturesToTrack(g,300,.015,4,blockSize=5)[:,0,:];tree=cKDTree(pts)
            for name,guess in zip('ABD',START[ep]):
                if guess is None:continue
                d,j=tree.query(2*np.array(guess));point=pts[j:j+1].copy()
                if d<12:
                    cv.cornerSubPix(g,point,(4,4),(-1,-1),(3,32,.01));corners[name]=point[0].tolist()
        if stage=='carry' and ep>=353:lines['BC']=line(im,'left',ep,stage)
        if stage in ('down','release') and ep>=353:lines['AB']=line(im,'bottom',ep,stage)
        if stage in ('down','release') and ep<353:
            lines['BC']=line(im,'t1left',ep,stage)
            if ep==117:lines['CD']=line(im,'t1top',ep,stage)
            if ep in (0,78,196,274,313,145,235):lines['AB']=line(im,'bottom',ep,stage)
        lines={k:v for k,v in lines.items() if v};result.append(dict(ep=ep,stage=stage,corners=corners,lines=lines,tip=jaw))
        for pts in [*lines.values(),list(corners.values())]:
            for p in pts:cv.circle(im,tuple(np.rint(p).astype(int)),4,(35,245,30),-1)
        if jaw:cv.drawMarker(im,tuple(np.rint(jaw).astype(int)),(40,145,255),cv.MARKER_CROSS,15,2)
        small=cv.resize(im,(192,144));cv.putText(small,f'{ep} {stage}',(4,139),0,.42,(100,230,230),1);tiles.append(small)
    cv.imwrite(str(OUT/'task_labels_review.jpg'),np.vstack([np.hstack(tiles[i:i+6]) for i in range(0,len(tiles),6)]))
    (OUT/'task_labels.json').write_text(json.dumps(result))
if __name__=='__main__':run()
