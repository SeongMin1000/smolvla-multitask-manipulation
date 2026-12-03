"""Render the fixed-camera frames used for the image-space region check."""
import csv
import io
import subprocess
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont

out=Path(__file__).resolve().parent
dest=out.parents[2]/"var/sites/panda-rgb-rollout-10k/dist/50k"
rows=list(csv.DictReader((out/"film_descent.csv").open()))
fontpath="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
small=ImageFont.truetype(fontpath,15,index=1)
title=ImageFont.truetype(fontpath,26,index=1)
for color,name in (("red","빨강"),("green","초록")):
    samples={(int(r["seed"]),r["task"]):r for r in rows if r["color"]==color}
    seeds=sorted({s for s,t in samples})
    tile_w,tile_h=224,130
    sheet=Image.new("RGB",(3*(tile_w*2+14)+20,91+((len(seeds)+2)//3)*tile_h),(249,250,248))
    draw=ImageDraw.Draw(sheet)
    draw.text((12,4),f"{name} 블록이 목표판으로 내려오는 순간",font=title,fill="#172936")
    draw.text((13,48),"같은 배치의 슬롯·적층 영상을 나란히 표시했다. 각 컷은 고정 카메라 영상에서 추출했다.",font=small,fill="#3e4e58")
    for k,seed in enumerate(seeds):
        for j,(task,label) in enumerate((("slot","슬롯"),("stack","적층"))):
            sx=10+(k%3)*(2*tile_w+14)+j*tile_w
            sy=84+k//3*tile_h
            row=samples.get((seed,task))
            draw.text((sx,sy),f"{seed}   {label}"+(f"   {float(row['seconds']):.2f} s" if row else ""),font=small,fill="#173442")
            if row:
                ff=["ffmpeg","-loglevel","error","-threads","1","-ss",row["seconds"],"-i",str(dest/"media"/f"{seed}-{task}.mp4"),"-frames:v","1","-vf","crop=280:126:116:141,scale=220:99","-f","image2pipe","-vcodec","png","pipe:1"]
                frame=Image.open(io.BytesIO(subprocess.check_output(ff)))
                sheet.paste(frame,(sx,sy+26))
            else:
                draw.text((sx+22,sy+59),"하강 관측 없음",font=small,fill="#79858d")
    sheet.save(dest/f"{color}-descent.jpg",quality=91,optimize=True)
