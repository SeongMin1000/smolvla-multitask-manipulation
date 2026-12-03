"use strict";
const $ = selector => document.querySelector(selector);
const TASKS = {slot:"슬롯 배치",stack:"중앙 적층"};
const COLORS = ["빨강","노랑","초록"];
const label = {red:"빨강",yellow:"노랑",green:"초록"};
const allSeeds = [...new Set(original.map(row=>row.seed))].sort((a,b)=>a-b);
const filter = $("#filter"), nav = $("#seeds"), play = $("#play"), slider = $("#timeline"), speed = $("#speed");
const formatTime = seconds => Math.floor(seconds/60)+":"+String(Math.floor(seconds%60)).padStart(2,"0");
const names = items => items.length ? items.map(item=>label[item]).join(" · ") : "없음";
const goalNames = values => COLORS.filter((_,i)=>values[i]).join(" · ") || "없음";
let seed = Number(new URLSearchParams(location.search).get("seed"));
if(!allSeeds.includes(seed)) seed=152;
let recordings = recorded, players=[], controller, revision=0, playing=false, clockFrame;
const stats = [
  ["들어 올린 블록",r=>names(r.lifted)],
  ["목표 도달 순서",r=>names(r.placed_order)],
  ["종료 시 목표",r=>goalNames(r.final_at_goal)]
];
for (const task of Object.keys(TASKS)){
  const rows = original.filter(r=>r.task===task);
  $("#total-"+task).textContent=rows.filter(r=>r.success).length+" / "+rows.length;
}
function visibleSeeds(){
  return allSeeds.filter(s=>{
    const pair=original.filter(r=>r.seed===s);
    switch(filter.value){
      case "fail":return pair.some(r=>!r.success);
      case "both":return pair.every(r=>r.success);
      case "slotFail":return pair.some(r=>r.task==="slot" && !r.success);
      case "stackFail":return pair.some(r=>r.task==="stack" && !r.success);
      case "lifted":return pair.some(r=>r.lifted.length===3);
      default:return true;
    }
  });
}
function renderSeeds(){
  nav.replaceChildren();
  for(const s of visibleSeeds()){
    const btn=document.createElement("button");
    btn.type="button";btn.textContent=s;btn.dataset.seed=s;
    btn.setAttribute("aria-label","시드 "+s);btn.setAttribute("aria-pressed",String(s===seed));
    btn.onclick=()=>selectSeed(s);nav.append(btn);
  }
}
function showTime(t){
  slider.value=t;
  $("#time").textContent=formatTime(t)+" / "+formatTime(Number(slider.max));
}
function pause(){
  playing=false;cancelAnimationFrame(clockFrame);players.forEach(p=>p.pause());
  play.textContent="동시 재생";
}
function seek(t){
  for(const p of players){
    if(p.readyState<1)continue;
    p.currentTime=Math.min(t,p.duration);
    if(playing && p.paused && t<p.duration)p.play().catch(()=>{});
  }
  showTime(t);
}
function longest(){
  return players.reduce((a,b)=>a.duration>=b.duration?a:b);
}
function tick(){
  if(!playing) return;
  const leader=longest(), t=leader.currentTime;
  showTime(t);
  for(const p of players){
    if(p!==leader && !p.seeking && !p.ended && Math.abs(p.currentTime-Math.min(t,p.duration))>.6) p.currentTime=Math.min(t,p.duration);
  }
  if(leader.ended){pause();return;}
  clockFrame=requestAnimationFrame(tick);
}
function showDifference(card,row,replay){
  const fields=[["완주",r=>r.success?"완주":"미완주"],...stats,["길이",r=>r.steps+"스텝"]];
  const differences=fields.map(([field,get])=>[field,get(row),get(replay)]).filter(x=>x[1]!==x[2]);
  if(!differences.length)return;
  const detail=card.querySelector(".difference");detail.hidden=false;
  for(const [field,old,current] of differences){
    const p=document.createElement("p");p.textContent=field+" — 원 평가 "+old+" / 재현 "+current;
    detail.querySelector("div").append(p);
  }
}
function selectSeed(value){
  const gen=++revision;pause();
  controller?.abort();controller=new AbortController();
  for(const p of players)if(p.src.startsWith("blob:"))URL.revokeObjectURL(p.src);
  players=[];seed=value;$("#other").href="original.html?seed="+seed;renderSeeds();$("#cards").replaceChildren();
  if(location.protocol.startsWith("http")){
    const url=new URL(location.href);url.searchParams.set("seed",seed);history.replaceState(null,"",url);
  }
  $("#seed-title").textContent="시드 "+seed;
  play.disabled=true;slider.disabled=true;
  const onReady=()=>{
    if(gen!==revision || players.length!==2 || players.some(p=>p.readyState<1))return;
    slider.max=longest().duration;showTime(0);
    play.disabled=false;slider.disabled=false;
  };
  let available=0;
  for(const [task,title] of Object.entries(TASKS)){
    const row=original.find(r=>r.seed===seed && r.task===task);
    const replay=recordings.find(r=>r.seed===seed && r.task===task);
    const shown=replay||row;
    const card=$("#card").content.firstElementChild.cloneNode(true);
    card.querySelector("h3").textContent=title;
    const badge=card.querySelector(".outcome");badge.textContent=(replay?"재촬영 ":"원 평가 ")+(shown.success?"완주":"미완주");
    badge.classList.toggle("success",shown.success);
    if(replay && row.success!==replay.success){
      const outcomes=document.createElement("span");outcomes.className="pair-outcomes";
      const previous=document.createElement("span");
      previous.className="outcome"+(row.success?" success":"");
      previous.textContent="원 평가 "+(row.success?"완주":"미완주");
      badge.replaceWith(outcomes);outcomes.append(previous,badge);
    }
    const dl=card.querySelector("dl");
    for(const [field,get] of stats){
      const dt=document.createElement("dt"),dd=document.createElement("dd");
      dt.textContent=field;dd.textContent=get(shown);dl.append(dt,dd);
    }
    const v=card.querySelector("video"),link=card.querySelector(".expand");
    v.setAttribute("aria-label",seed+" "+title+" 재현 영상");players.push(v);
    if(replay){
      available++;
      const file="media/"+seed+"-"+task;
      v.dataset.movie=file+".mp4";v.poster=file+".jpg";link.href=file+".mp4";
      card.querySelector(".duration").textContent="재현 영상 · "+(shown.steps/20).toLocaleString("ko-KR")+"초 · 20fps";
      showDifference(card,row,replay);
      v.playbackRate=Number(speed.value);v.addEventListener("loadedmetadata",onReady);
      if(location.protocol==="file:")v.src=link.href;
      else fetch(link.href,{signal:controller.signal}).then(r=>{
        if(!r.ok)throw Error("media unavailable");return r.blob();
      }).then(blob=>{if(revision===gen)v.src=URL.createObjectURL(blob);}).catch(err=>{
        if(revision===gen && err.name!=="AbortError")$("#status").textContent="영상 파일을 열 수 없습니다. 새로고침 후 다시 시도해 주세요.";
      });
    }else{
      v.hidden=true;link.hidden=true;card.querySelector(".pending").hidden=false;
      card.querySelector(".duration").textContent="원 평가 기록";
    }
    $("#cards").append(card);
  }
  slider.max=Math.max(...original.filter(r=>r.seed===seed).map(r=>r.steps/20));showTime(0);
  $("#status").textContent=available===2?"같은 시각에서 두 영상을 비교합니다. 먼저 끝난 영상은 마지막 프레임에서 멈춥니다.":
      "현재 "+recordings.length+" / 60편 준비됨 · 완료되는 영상을 자동으로 반영합니다.";
}
play.onclick=async()=>{
  if(playing){pause();return;}
  if(longest().ended || Number(slider.value)>=Number(slider.max)-.05)seek(0);
  const gen=revision;playing=true;play.textContent="일시 정지";
  try{
    await Promise.all(players.filter(p=>p.currentTime<p.duration-.001).map(p=>p.play()));
    if(gen===revision && playing)tick();
  }catch(err){if(gen===revision){pause();$("#status").textContent="영상을 재생할 수 없습니다. 다시 시도해 주세요.";}}
};
slider.oninput=()=>seek(Number(slider.value));
speed.onchange=()=>players.forEach(p=>p.playbackRate=Number(speed.value));
filter.onchange=()=>{const visible=visibleSeeds();selectSeed(visible.includes(seed)?seed:visible[0]);};
selectSeed(seed);
async function updateCatalog(){
  if(!location.protocol.startsWith("http") || recordings.length===original.length)return;
  try{
    const r=await fetch("catalog.json",{cache:"no-store"});
    if(r.ok){
      const next=await r.json();
      const before=recordings.filter(row=>row.seed===seed).length;
      recordings=next;
      if(before!==recordings.filter(row=>row.seed===seed).length)selectSeed(seed);
    }
  }catch(err){ /* The next refresh retries temporary local-server errors. */ }
  finally{if(recordings.length<original.length)setTimeout(updateCatalog,7000);}
}
if(recordings.length<original.length)setTimeout(updateCatalog,7000);
