from pathlib import Path
import cv2,numpy as np,pandas as pd
OUT=Path(__file__).resolve().parent
C=['Red','Yellow','Wood','Green','Blue']
def detect(im,c):
 roi=im[140:375,145:495]
 h,s,v=cv2.split(cv2.cvtColor(roi,cv2.COLOR_BGR2HSV))
 rules=[((h<10)|(h>171))&(s>100)&(v>45),(h>=21)&(h<39)&(s>130)&(v>80),(h>=8)&(h<27)&(s>48)&(s<148)&(v>66),(h>=41)&(h<95)&(s>70)&(v>33),(h>=99)&(h<=134)&(s>61)&(v>30)&(v<175)]
 mask=cv2.morphologyEx(rules[c].astype('uint8'),cv2.MORPH_OPEN,np.ones((3,3),'uint8'))
 n,_,stats,centers=cv2.connectedComponentsWithStats(mask)
 cand=sorted([(a,*centers[i],w,ht) for i,(x,y,w,ht,a) in enumerate(stats[1:],1) if 350<=a<=3500 and 19<=w<=74 and 18<=ht<=72],reverse=True)
 if not cand:return (np.nan,)*6
 a,x,y,w,ht=cand[0]
 return x+145,y+140,a,w,ht,len(cand)
if __name__=="__main__":
 rows=[]
 for ep in range(575):
  for i,c in enumerate(C,1):
   im=cv2.imread(f'/tmp/audit575_frames/{ep:03}_{i}.jpg')
   rows.append([ep,1 if ep<353 else 2,c,*detect(im,i-1)])
 df=pd.DataFrame(rows,columns='episode task color u v pixels width height candidates'.split())
 df.to_csv(OUT/'top_blocks.csv',index=False)
 print(df.groupby(['task','color'])[['u','v','pixels','candidates']].agg(['min','median','max','count']).round(1).to_string())
