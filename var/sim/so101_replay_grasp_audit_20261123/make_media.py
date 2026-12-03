import csv,json,subprocess,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import cv2 as cv
import numpy as np
import mujoco
from lerobot.grad_project.simulation import full_expert_replay as old
from lerobot.grad_project.simulation.random_task_rollouts import BASE
from lerobot.grad_project.simulation.environment import SO101Environment
P=Path(__file__).resolve().parent;SITE=P/'site';D=SITE/'media';data=json.loads((P/'analysis.json').read_text())
configs=json.load(open(BASE/'ep353/config.json'));cases={x['episode']:x for x in json.load(open(old.OUT/'cases.json'))}
def encode_pair(real,sim,view,start,count,dest,real_crop=None):
    if real_crop is None:real_crop='null'
    flt=f'[0:v]{real_crop},scale=576:432,setsar=1,setpts=PTS-STARTPTS[a];[1:v]{view},scale=576:432,setsar=1,setpts=PTS-STARTPTS[b];[a][b]hstack'
    cmd=['ffmpeg','-loglevel','error','-y','-threads','1','-ss',f'{start:.6f}','-i',str(real),'-threads','1','-ss',f'{start:.6f}','-i',str(sim),'-filter_complex_threads','1','-filter_complex',flt,'-frames:v',str(count),'-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)]
    subprocess.run(cmd,check=True)
def publication(r):
    ep=r['episode'];cid=r['id']; first=r['start']//3;last=(r['stop']+2)//3;n=last-first+1
    for cam,crop in [('top',0),('wrist',640)]:
        dest=D/f'{cid}_{cam}.mp4'
        encode_pair(old.OUT/f'ep{ep}_real_{cam}.mp4',old.OUT/f'ep{ep}_sim.mp4',f'crop=640:480:{crop}:0',first/10,n,dest)
    pic=D/f'{cid}.jpg'
    subprocess.run(['ffmpeg','-v','error','-y','-threads','1','-ss',str(round((r['close']/30-first/10)*10)/10),'-i',str(D/f'{cid}_top.mp4'),'-frames:v','1','-vf','scale=864:324','-threads','1',str(pic)],check=True)
    trial=next(((x,y,k) for x,y,k in r['sens'] if k>=10),None)
    if trial:
        dx,dy,expected=trial;case=cases[ep];trace=json.load(open(old.OUT/f'ep{ep}_trace.json'));c=r['color']
        env=SO101Environment(BASE/'ep353/scene.xml',configs,False);renv=SO101Environment(BASE/'ep353/scene.xml',configs,True)
        env.reset(case['state'],case['blocks']);cap=cv.VideoCapture(str(old.OUT/f'ep{ep}_sim.mp4'));cap.set(cv.CAP_PROP_POS_FRAMES,first)
        gid=env.id('geom','block_'+c+'_geom');bid=env.id('body','block_'+c);names=[mujoco.mj_id2name(env.model,mujoco.mjtObj.mjOBJ_GEOM,i) or '' for i in range(env.model.ngeom)];good=[]
        dest=D/f'{cid}_shift.mp4'
        w=subprocess.Popen(['ffmpeg','-v','error','-y','-f','rawvideo','-pix_fmt','rgb24','-s','1152x432','-r','10','-i','-','-an','-c:v','libx264','-threads','1','-preset','veryfast','-crf','20','-pix_fmt','yuv420p','-movflags','+faststart',str(dest)],stdin=subprocess.PIPE)
        try:
            for i in range(last*3+1):
                if i==r['start']:
                    q=env.block_joints[c];env.data.qpos[q:q+2]+=np.array([dx,dy])*.001
                if i>=first*3 and i%3==0:
                    yes,base=cap.read();assert yes
                    renv.data.qpos[:]=env.data.qpos;mujoco.mj_forward(renv.model,renv.data)
                    im=np.hstack([cv.resize(base[:,:640,::-1],(576,432)),cv.resize(renv.image('top'),(576,432))]);w.stdin.write(im.tobytes())
                env.step(trace[i]['command'])
                if r['start']<=i<r['release']:
                    sides=set()
                    for con in env.data.contact[:env.data.ncon]:
                        if con.dist<=.0005 and gid in (con.geom1,con.geom2):
                            other=con.geom2 if con.geom1==gid else con.geom1
                            if names[other].startswith('fixed_pad'):sides.add(1)
                            if names[other].startswith('moving_pad'):sides.add(2)
                    good.append(len(sides)==2 and env.data.xpos[bid,2]>.035)
            edges=np.flatnonzero(np.diff(np.r_[False,good,False]));got=int(np.max(edges[1::2]-edges[::2],initial=0));assert got==expected,(cid,got,expected)
        finally:
            w.stdin.close();assert w.wait()==0;cap.release();env.close();renv.close()
    return cid,n
if __name__=='__main__':
    cv.setNumThreads(1)
    with ProcessPoolExecutor(max_workers=4) as pool:
        for cid,n in pool.map(publication,data['cases']):print(cid,n,flush=True)
