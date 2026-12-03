"use strict";
const $=s=>document.querySelector(s);
const titles={slot:"슬롯 배치",stack:"중앙 적층"}, colors=["#c94835","#e7b632","#23835c"], names=["빨강","노랑","초록"];
const allSeeds=[...new Set(original.map(r=>r.seed))].sort((a,b)=>a-b);
const filter=$("#filter"), nav=$("#seeds"),play=$("#play"),slider=$("#timeline"),speed=$("#speed");
let yMin=-150,yMax=150;
let seed=Number(new URLSearchParams(location.search).get("seed")), version=0, traces=[], t=0, playing=false,last=0, timer,controller;
if(!allSeeds.includes(seed))seed=allSeeds[0];
for(const task of Object.keys(titles))$("#total-"+task).textContent=original.filter(r=>r.task===task && r.success).length+" / "+allSeeds.length;
function eligible(s){
  const rows=original.filter(r=>r.seed===s);
  switch(filter.value){
    case "both":return rows.every(r=>r.success);
    case "fail":return rows.some(r=>!r.success);
    case "slotFail":return rows.some(r=>r.task==="slot"&&!r.success);
    case "stackFail":return rows.some(r=>r.task==="stack"&&!r.success);
    case "lifted":return rows.some(r=>r.lifted.length===3);
    default:return true;
  }
}
function draw(item){
  const {canvas,data,row,note}=item,ctx=canvas.getContext("2d");
  const w=canvas.width,h=canvas.height,frame=Math.min(row.steps-1,Math.floor(t*20)), a=data.subarray(frame*15,frame*15+15);
  ctx.fillStyle="#f6f8f7";ctx.fillRect(0,0,w,h);
  const mid=w/2;
  ctx.strokeStyle="#cfdbda";ctx.beginPath();ctx.moveTo(mid,0);ctx.lineTo(mid,h);ctx.stroke();
  const scale=Math.min(.92,(mid-16)/(yMax-yMin)), y0=mid/2-(yMax+yMin)*scale/2, topX=y=>y0+y*scale,topY=x=>h*.54+x*scale;
  const sideX=y=>mid+y0+y*scale, sideY=z=>h-27-z*scale;
  ctx.fillStyle="#e0e8e5";ctx.strokeStyle="#778a85";ctx.lineWidth=2;
  ctx.fillRect(topX(-120),topY(-140),240*scale,80*scale);ctx.strokeRect(topX(-120),topY(-140),240*scale,80*scale);
  ctx.beginPath();ctx.moveTo(mid+15,sideY(0));ctx.lineTo(w-15,sideY(0));ctx.stroke();
  ctx.fillStyle="#394f52";ctx.font="17px sans-serif";ctx.fillText("위에서",16,25);ctx.fillText("옆에서",mid+16,25);
  function mark(x,y){
    ctx.strokeStyle="#102b39";ctx.lineWidth=3;ctx.beginPath();ctx.moveTo(x-8,y);ctx.lineTo(x+8,y);ctx.moveTo(x,y-8);ctx.lineTo(x,y+8);ctx.stroke();
  }
  for(const i of [0,1,2].sort((i,j)=>a[3*i+2]-a[3*j+2])){
    const y=a[3*i], x=a[3*i+1],z=a[3*i+2];
    ctx.fillStyle=colors[i];ctx.strokeStyle="#345254";ctx.lineWidth=1;
    for(const rect of [[topX(y)-20*scale,topY(x)-20*scale,40*scale,40*scale],[sideX(y)-20*scale,sideY(z)-10*scale,40*scale,20*scale]]){
      ctx.fillRect(...rect);ctx.strokeRect(...rect);
    }
  }
  mark(topX(a[9]),topY(a[10]));mark(sideX(a[9]),sideY(a[11]));
  const held=names.filter((_,i)=>a[12+i]===1);
  note.textContent="시뮬레이션 스텝 "+(frame+1).toLocaleString()+" / "+row.steps.toLocaleString()+" · 양쪽 손가락 파지 "+(held.join(", ")||"없음");
}
const fmt=s=>Math.floor(s/60)+":"+String(Math.floor(s%60)).padStart(2,"0");
function seek(v){t=Math.min(Number(slider.max),Math.max(0,v));slider.value=t;$("#time").textContent=fmt(t)+" / "+fmt(Number(slider.max));traces.forEach(draw);}
function pause(){playing=false;play.textContent="동시 재생";cancelAnimationFrame(timer);}
function tick(now){if(!playing)return;seek(t+(now-last)/1000*Number(speed.value));last=now;if(t>=Number(slider.max))pause();else timer=requestAnimationFrame(tick);}
async function selectSeed(s){
  const rev=++version;pause();seed=s;$("#compare-model").href="../fullft-100k-new30/?seed="+seed;
  controller?.abort();controller=new AbortController();
  $("#other").href="index.html?seed="+seed;
  const url=new URL(location.href);url.searchParams.set("seed",seed);history.replaceState(null,"",url);
  nav.replaceChildren();
  for(const n of allSeeds.filter(eligible)){
    const b=document.createElement("button");b.type="button";b.textContent=n;b.setAttribute("aria-pressed",String(n===s));b.onclick=()=>selectSeed(n);nav.append(b);
  }
  $("#seed-title").textContent="시드 "+s;$("#cards").replaceChildren();traces=[];play.disabled=true;slider.disabled=true;
  const rows=original.filter(r=>r.seed===s);slider.max=Math.max(...rows.map(r=>r.steps/20));seek(0);
  $("#status").textContent="좌표 읽는 중";
  try{
    const pairs=await Promise.all(rows.map(async row=>{
      const response=await fetch("traces/"+s+"-"+row.task+".bin",{signal:controller.signal});
      if(!response.ok)throw Error("trace");
      const data=new Float32Array(await response.arrayBuffer());
      if(data.length!==row.steps*15)throw Error("trace length");
      return {row,data};
    }));
    if(rev!==version)return;
    yMin=-150;yMax=150;
    for(const {data} of pairs){
      for(let n=0;n<data.length;n+=15){for(const offset of [0,3,6,9]){yMin=Math.min(yMin,data[n+offset]-21);yMax=Math.max(yMax,data[n+offset]+21);}}
    }
    for(const pair of pairs){
      const article=document.createElement("article");article.className="trace-panel";
      const head=document.createElement("div");head.className="card-top";
      const title=document.createElement("h3");title.textContent=titles[pair.row.task];
      const badge=document.createElement("span");badge.className="outcome"+(pair.row.success?" success":"");badge.textContent=""+(pair.row.success?"완주":"미완주");
      head.append(title,badge);
      const canvas=document.createElement("canvas");canvas.width=640;canvas.height=370;
      canvas.setAttribute("aria-label",s+"번 "+title.textContent+" 블록과 손목 위치");
      const note=document.createElement("p");note.className="trace-foot";
      article.append(head,canvas,note);$("#cards").append(article);
      traces.push({...pair,canvas,note});
    }
    play.disabled=false;slider.disabled=false;$("#status").textContent="";seek(0);
  }catch(err){if(rev===version)$("#status").textContent="좌표를 열 수 없습니다. 로컬 서버 주소에서 다시 시도해 주세요.";}
}
filter.onchange=()=>selectSeed(eligible(seed)?seed:allSeeds.find(eligible));
play.onclick=()=>{if(playing){pause();return;}if(t>=Number(slider.max))seek(0);playing=true;last=performance.now();play.textContent="일시 정지";timer=requestAnimationFrame(tick);};
slider.oninput=()=>seek(Number(slider.value));
selectSeed(seed);
