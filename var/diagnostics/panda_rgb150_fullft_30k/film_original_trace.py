"""Render measured original trajectories when camera replays diverge."""
import csv,json,subprocess
from pathlib import Path
import numpy as np
from PIL import Image,ImageDraw,ImageFont
out=Path(__file__).resolve().parent
media=out.parents[1]/'sites/panda-rgb-rollout-10k/dist/fullft-30k-bias/media'
src=Path('/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201/heldout/030000')
events={}
for r in csv.DictReader((out/'events.csv').open()):
    if r['stage']=='opening' and r['task']=='slot':events.setdefault((r['seed'],r['color']),int(r['step']))
font=ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf',16)
palette=['#ce4436','#d2a51d','#368a55']
colors=['red','yellow','green']
for r in csv.DictReader((out/'same_layout_demo.csv').open()):
    s,c=r['seed'],r['color'];stem=s+'-'+c
    if c not in ('red','green') or r['correct_order']!='True' or float(r['toward'])<=0 or (media/(stem+'.json')).exists():continue
    tick=events[s,c]
    with np.load(src/(s+'-slot.npz')) as d:
        meta=json.loads(str(d['meta']));world=d['pos'];wrist=d['wrist']
    start,end=tick-60,min(tick+30,len(world))
    ids=slice(start-1,end); xyz=1000*(world[ids]-np.r_[meta['center'],meta['table_z']])
    hand=1000*(wrist[ids]-np.r_[meta['center'],meta['table_z']]); i=colors.index(c)
    cmd=['ffmpeg','-v','error','-y','-f','rawvideo','-pixel_format','rgb24','-video_size','1024x512','-framerate','20','-i','pipe:0','-an','-c:v','libx264','-threads','2','-crf','19','-g','20','-pix_fmt','yuv420p','-movflags','+faststart',str(media/(stem+'.partial.mp4'))]
    enc=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for t,pts in enumerate(xyz):
        im=Image.new('RGB',(1024,512),'#f0f4f3');g=ImageDraw.Draw(im)
        g.line((512,0,512,512),fill='#aab7b3',width=2)
        for panel in (0,1):
            ox=256+512*panel; scale=1.55
            def projection(q):
                return (ox+scale*q[1], (346-scale*q[0]) if panel==0 else (390-scale*q[2]))
            top,bottom=(284,408) if panel==0 else (390,407)
            g.rectangle([ox-186,top,ox+186,bottom],fill='#d8e1de',outline='#8c9c97',width=2)
            tx=ox+(-80 if c=='red' else 80)*scale
            for yy in range(top-30,bottom+1,11):g.line((tx,yy,tx,yy+5),fill='#425b53',width=2)
            path=[projection(a) for a in xyz[:t+1,i]]
            if len(path)>1:g.line(path,fill=palette[i],width=4)
            for j,p in enumerate(pts):
                x,y=projection(p);rad=31;h=31 if panel==0 else 15.5
                g.rectangle((x-rad,y-h,x+rad,y+h),fill=palette[j],outline='#243832',width=3 if j==i else 1)
            x,y=projection(hand[t]);g.ellipse((x-5,y-5,x+5,y+5),fill='#fdfdfd',outline='#253832',width=2)
            g.text((ox-202,445),'LEFT                  CENTER                  RIGHT',fill='#3d514c',font=font)
        if t==tick-start:im.save(media/(stem+'.jpg'),quality=92)
        enc.stdin.write(im.tobytes())
    enc.stdin.close();assert enc.wait()==0
    (media/(stem+'.partial.mp4')).replace(media/(stem+'.mp4'))
    body=dict(id=stem,seed=int(s),color=c,offset=float(r['toward']),demo=float(r['extra_toward_opening_mm']),
              success=r['success']=='True',placed=r['final_at_goal']=='True',openingFrame=tick-start,openingStep=tick,
              firstStep=start,frames=len(xyz),source='trace',y=np.round(xyz[:,i,1],2).tolist())
    (media/(stem+'.json')).write_text(json.dumps(body));print('original trace',stem)
