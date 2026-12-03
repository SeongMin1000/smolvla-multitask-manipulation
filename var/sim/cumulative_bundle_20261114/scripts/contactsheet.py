from pathlib import Path
import subprocess,cv2,numpy as np
P=Path('var/sim/cumulative_bundle_20261114');rows=[]
for seed in [1030,1031]:
 ims=[]
 for t in [0,5,10,15,19]:
  b=subprocess.check_output(['ffmpeg','-v','error','-ss',str(t),'-i',str(P/f'ep372_postrelease_cumulative_s{seed}.mp4'),'-frames:v','1','-f','rawvideo','-pix_fmt','rgb24','pipe:1']);im=np.frombuffer(b,np.uint8).reshape(480,1280,3)[:,:640];im=cv2.resize(im,(320,240));cv2.putText(im,f'seed{seed} t={t}s',(5,230),0,.5,(255,255,0),1);ims.append(im)
 rows.append(np.hstack(ims))
cv2.imwrite(str(P/'ep372_postrelease_contactsheet.jpg'),cv2.cvtColor(np.vstack(rows),cv2.COLOR_RGB2BGR))
