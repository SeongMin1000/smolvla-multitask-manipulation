"""Estimate the visible held block and black target marking on actual wrist frames."""
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image,ImageDraw
from frames import CACHE,OUT

COLORS=("Red","Yellow","Wood","Green","Blue")

def longest_run(ok):
    spans=np.flatnonzero(np.diff(np.r_[0,ok.astype(int),0]))
    if not len(spans): return None
    return max(zip(spans[::2], spans[1::2]),key=lambda a:a[1]-a[0])


def masks(im,color):
    hsv=cv2.cvtColor(im,cv2.COLOR_BGR2HSV)
    h,s,v=cv2.split(hsv)
    b,g,r=im.astype(float).transpose(2,0,1)
    yy,xx=np.indices(h.shape)
    expected={
        "Red": ((h<12)|(h>159))&(s>38)&(r>g+8),
        "Yellow": (h>12)&(h<47)&(s>52)&(r>b+5),
        "Wood": (r>=b-27)&(r>=g-14)&(v>35)&(v<234)&(s<154),
        "Green": (h>40)&(h<=98)&(s>65)&(g>r+6),
        "Blue": (h>=94)&(h<=123)&(s>72)&(b>=r+8),
    }[color]
    expected &= (xx>=67)&(xx<=237)
    # Estimate the vertical span through the middle of the held object, then
    # bound the search by its sides. A dark tape strip can touch a blue face.
    occupied=(expected[:,128:177].mean(axis=1)>.52).astype(np.uint8)
    occupied=cv2.morphologyEx(occupied[:,None],cv2.MORPH_CLOSE,np.ones((9,1),np.uint8))[:,0]
    span=longest_run(occupied)
    if span is None: return np.zeros_like(h,bool),np.zeros_like(h,bool)
    y0,y1=span
    mid=expected[int(y0+.14*(y1-y0)):max(int(y0+.85*(y1-y0)),y0+1)]
    cols=np.flatnonzero(mid.mean(axis=0)>.63)
    if len(cols)<30: return np.zeros_like(h,bool),np.zeros_like(h,bool)
    x0=int(np.clip(cols.min(),70,120)); x1=int(np.clip(cols.max(),174,237))
    window=(xx>=x0-7)&(xx<=x1+7)&(yy>=y0-9)&(yy<=y1+9)
    expected &= window
    candidates=cv2.morphologyEx(expected.astype("uint8"),cv2.MORPH_OPEN,np.ones((3,3),np.uint8))
    n,labels,stats,_=cv2.connectedComponentsWithStats(candidates)
    if n==1: return np.zeros_like(h,bool),np.zeros_like(h,bool)
    kernel=np.exp(-((xx-151)/40)**2-((yy-66)/46)**2)
    value=np.bincount(labels.ravel(),weights=kernel.ravel(),minlength=n)
    component=labels==(1+np.argmax(value[1:]))
    hull=cv2.convexHull(cv2.findNonZero(component.astype("uint8")))
    block=cv2.fillConvexPoly(np.zeros_like(h),hull,1)
    # Fit a local foreground/background model. Include shadowed/unsaturated faces.
    patch=cv2.dilate(block,np.ones((21,21),np.uint8)).astype(bool)&window
    mask=np.full_like(h,cv2.GC_BGD)
    mask[patch]=cv2.GC_PR_BGD
    mask[block.astype(bool)&window]=cv2.GC_PR_FGD
    sure=cv2.erode(component.astype("uint8"),np.ones((7,7),np.uint8)).astype(bool)&(xx>82)&(xx<222)
    if sure.any() and (~patch).any():
        mask[sure]=cv2.GC_FGD
        cv2.setRNGSeed(575)
        cv2.grabCut(im,mask,None,None,None,2,cv2.GC_INIT_WITH_MASK)
        fg=(mask%2).astype(np.uint8)
        n,lab,_,_=cv2.connectedComponentsWithStats(fg)
        if n>1:
            use=lab==(1+np.argmax(np.bincount(lab[sure].ravel(),minlength=n)[1:]))
            block=cv2.fillConvexPoly(np.zeros_like(h),cv2.convexHull(cv2.findNonZero(use.astype("uint8"))),1)
    block=block.astype(bool)
    # Tape appears as a long dark strip on white paper. Require proximity to
    # paper and suppress the purple fingers, held object and saturated objects.
    paper=(np.minimum(np.minimum(b,g),r)>133)&(v.astype(float)-np.minimum(np.minimum(b,g),r)<80)
    dist=cv2.distanceTransform((~paper).astype(np.uint8),cv2.DIST_L2,3)
    luma=.299*r+.587*g+.114*b
    purple=(h>=121)&(h<=164)&(s>58)
    # Suppress both fixed and moving fingers in their usual image regions,
    # including joint shadows, which can be nearly black or dark blue.
    jaw_color=(h>=107)&(h<168)&(s>54)
    jaw_zone=((xx<99)&(yy>62+.70*(88-xx))) | ((xx>208)&(yy>45)) | ((yy>144)&(xx<120))
    jaw=cv2.morphologyEx((jaw_zone&jaw_color).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8)).astype(bool)
    other=((h<15)|(h>163))&(s>65)&(r>g+6) | ((h>15)&(h<95)&(s>65))
    tape=(luma<68)&(dist<=34)&~block&~purple&~other&~jaw
    tape&=~((h>=94)&(h<123)&(s>95)&(b>63)&(b>2.5*g+18))
    # Discard small dark isolated patches.
    n,labels,stats,_=cv2.connectedComponentsWithStats(cv2.morphologyEx(tape.astype("uint8"),cv2.MORPH_OPEN,np.ones((3,3),np.uint8)))
    valid=stats[:,cv2.CC_STAT_AREA]>62
    valid[0]=False
    return block,valid[labels]


def overlay(im,b,t):
    marked=im.copy()
    for m,c in ((b,(255,220,0)),(t,(35,120,255))):
        edges=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]
        cv2.drawContours(marked,edges,-1,c,1)
    return cv2.cvtColor(marked,cv2.COLOR_BGR2RGB)


def main():
    from concurrent.futures import ThreadPoolExecutor
    cv2.setNumThreads(1)
    scenes=pd.read_csv(OUT/"scenes.csv")
    sample=set(scenes.groupby("color").sample(n=10,random_state=713)["index"])
    sheet=Image.new("RGB",(1600,5*140),"white");draw=ImageDraw.Draw(sheet);counts=dict.fromkeys(COLORS,0)
    rows=[]
    def analyze(r):
        im=cv2.imread(str(CACHE/f"{r.ep:03}_{r.color}.png"))
        b,t=masks(im,r.color)
        thumb=Image.fromarray(overlay(im,b,t)).resize((160,120)) if r.index in sample else None
        return r,b.mean(),t.mean(),thumb
    with ThreadPoolExecutor(max_workers=5) as pool:
      for r,b,t,thumb in pool.map(analyze,scenes.itertuples(index=False)):
        rows.append((r.index,b*100,t*100))
        if thumb is not None:
            x=counts[r.color]*160; y=COLORS.index(r.color)*140;counts[r.color]+=1
            draw.text((x,y),f"{r.ep} {r.color} {b:.0%}/{t:.0%}",fill="black")
            sheet.paste(thumb,(x,y+18))
    sheet.save(OUT/"mask_audit.jpg",quality=94)
    pd.DataFrame(rows,columns=["index","block_pct","tape_pct"]).to_csv(OUT/"visibility.csv",index=False)


if __name__=="__main__":
    main()
