"use strict";
const picker = document.querySelector("#checkpoint");
const linkParams = new URLSearchParams(location.search);
picker.value = linkParams.get("step") === "10000" ? "10000" : "30000";
const seeds = [...new Set(checkpoints[picker.value].original.map(x => x.seed))];
let selectedSeed = seeds.includes(Number(linkParams.get("seed"))) ? Number(linkParams.get("seed")) : 124;
const tasks = {slot:"슬롯 배치", stack:"중앙 적층"};
const colors = {red:"빨강",yellow:"노랑",green:"초록"};
const cards = document.querySelector("#cards");
const nav = document.querySelector("#seeds");
const play = document.querySelector("#play");
const time = document.querySelector("#time");
const speed = document.querySelector("#speed");
const clock = document.querySelector("#clock");
const note = document.querySelector("#note");
let videos = [], running = false, generation = 0;
let mediaRequest;
function screenReady(){return videos.length===2 && videos.every(v=>v.readyState>=1);}
const fmt = t => Math.floor(t / 60) + ":" + String(Math.floor(t % 60)).padStart(2,"0");
function list(values){return values.length ? values.map(c=>colors[c]).join(" · ") : "없음"}
function pause(){
  running = false;
  videos.forEach(v=>v.pause());
  play.textContent = "동시 재생";
}
function seek(t){
  videos.forEach(v=>{ if (v.readyState) v.currentTime = Math.min(t,v.duration); });
  time.value = t;
  clock.textContent = fmt(t) + " / " + fmt(+time.max);
}
function sameResult(a,b){
  return ["steps","lifted","placed_order","final_at_goal","success"].every(k=>JSON.stringify(a[k])===JSON.stringify(b[k]));
}
function selectSeed(seed){
  generation++;
  const selection = generation;
  if(mediaRequest)mediaRequest.abort();
  mediaRequest = new AbortController();
  pause();
  for(const old of videos) if(old.src.startsWith("blob:")) URL.revokeObjectURL(old.src);
  play.disabled=true;time.disabled=true;
  nav.querySelectorAll("button").forEach(b=>b.setAttribute("aria-pressed",String(+b.dataset.seed===seed)));
  cards.replaceChildren();
  selectedSeed = seed;
  if(location.protocol==="http:" || location.protocol==="https:"){
    const url = new URL(location.href);
    url.searchParams.set("step",picker.value);
    url.searchParams.set("seed",String(seed));
    history.replaceState(null,"",url);
  }
  const {original, replays:recording, media:mediaRoot} = checkpoints[picker.value];
  const ready = recording.filter(row=>row.seed===seed).length===2;
  const changed = [];
  videos = Object.entries(tasks).map(([task,title])=>{
    const row = original.find(d=>d.seed===seed && d.task===task);
    const replay = recording.find(d=>d.seed===seed && d.task===task);
    if(replay && !sameResult(row,replay)) changed.push(title);
    const shown = replay || row;
    const article = document.createElement("article");
    article.className = "card";
    article.innerHTML = '<div class="cardhead"><h3></h3><div class="cardtools"><span class="fail"></span><a class="expand" target="_blank" rel="noopener">영상 크게 보기</a></div></div><video class="video" preload="metadata" muted playsinline></video><dl></dl>';
    article.querySelector("h3").textContent = title;
    article.querySelector(".fail").textContent = shown.success ? "완주" : "미완주";
    const dl = article.querySelector("dl");
    const goals = shown.final_at_goal.map((value,i)=>value ? ["red","yellow","green"][i] : null).filter(Boolean);
    for(const [key,value] of [["들어 올린 블록",list(shown.lifted)],["목표 도달 순서",list(shown.placed_order)],["종료 시 목표",list(goals)]]){
      const dt=document.createElement("dt"),dd=document.createElement("dd");
      dt.textContent=key;dd.textContent=value;dl.append(dt,dd);
    }
    if(replay && !sameResult(row,replay)){
      const comparison = document.createElement("details");
      comparison.className = "original";
      const heading = document.createElement("summary");
      heading.textContent = "원 평가 기록과 비교";
      const text = document.createElement("p");
      const originalGoals = ["red","yellow","green"].filter((_,i)=>row.final_at_goal[i]);
      text.textContent = "원 평가에서 들어 올린 블록은 "+list(row.lifted)+", 목표 도달 순서는 "+list(row.placed_order)+", 종료 시 목표에 있던 블록은 "+list(originalGoals)+"입니다.";
      comparison.append(heading,text);
      article.append(comparison);
    }
    const video = article.querySelector("video");
    video.setAttribute("aria-label","시드 "+seed+" "+title+" 재현 영상");
    const url=mediaRoot+seed+"-"+task+".mp4";
    video.dataset.movie=url;
    const expand=article.querySelector(".expand");
    expand.href=url;expand.setAttribute("aria-label","시드 "+seed+" "+title+" 영상 크게 보기");
    if(!replay){
      expand.hidden=true;
      video.hidden=true;
      article.querySelector(".cardhead").insertAdjacentHTML("afterend",'<p class="pending">재현 영상 녹화 중</p>');
      cards.append(article);
      return video;
    }
    if(location.protocol==="file:"){
      video.src=url;
    }else{
      fetch(url,{signal:mediaRequest.signal}).then(response=>{
        if(!response.ok)throw new Error("video unavailable");
        return response.blob();
      }).then(blob=>{if(selection===generation)video.src=URL.createObjectURL(blob);})
        .catch(err=>{if(selection===generation && err.name!=="AbortError") note.textContent="영상 파일을 불러올 수 없어요.";});
    }
    video.addEventListener("loadedmetadata",()=>{
      if(selection===generation && screenReady()){play.disabled=false;time.disabled=false;}
    });
    video.poster = mediaRoot+seed+"-"+task+".jpg";
    video.playbackRate = +speed.value;
    video.addEventListener("ended",()=>{if(running) pause();});
    video.addEventListener("error",()=>{if(video.isConnected && selection===generation){pause();note.textContent="영상 로딩 실패 · 페이지를 새로고침해 주세요.";}});
    cards.append(article);
    return video;
  });
  videos[0].addEventListener("timeupdate",()=>{
    if(selection!==generation)return;
    const t=videos[0].currentTime;
    time.value=t;clock.textContent=fmt(t)+" / "+fmt(+time.max);
    if(running && !videos[1].seeking && Math.abs(videos[1].currentTime-t)>0.6) videos[1].currentTime=t;
  });
  seek(0);
  if(!ready){note.textContent="원 평가 결과를 표시하고 있습니다. 녹화 완료 후 새로고침하면 영상을 볼 수 있습니다.";return;}
  note.textContent = "동일 체크포인트·시드 재현 영상 · 화면 왼쪽은 고정 카메라, 오른쪽은 손목 카메라 · 20fps."
    + (changed.length ? " "+changed.join("·")+"의 재현 결과가 원 평가와 달라, 영상 아래에 재현 결과와 원 기록을 함께 표시합니다." : "");
}
for(const seed of seeds){
  const b=document.createElement("button");b.type="button";b.dataset.seed=seed;b.textContent=seed;
  b.setAttribute("aria-label","시드 "+seed);b.onclick=()=>selectSeed(seed);nav.append(b);
}
play.onclick = async ()=>{
  if(running){pause();return;}
  if(videos.some(v=>v.ended))seek(0);
  const current = generation;
  try{
    running = true;play.textContent="일시 정지";
    await Promise.all(videos.map(v=>v.play()));
  }catch(err){
    if(current===generation){pause();note.textContent="영상을 재생할 수 없어요. 파일 로딩 후 다시 시도해 주세요.";}
  }
};
time.oninput=()=>seek(+time.value);
speed.onchange=()=>videos.forEach(v=>{v.playbackRate=+speed.value});
function selectCheckpoint(){
  const rows = checkpoints[picker.value].original;
  const body = document.querySelector("#lift-counts");
  body.replaceChildren();
  for(const [task,title] of Object.entries(tasks)){
    const group = rows.filter(row=>row.task===task);
    document.querySelector("#"+task+"-count").textContent=group.filter(row=>row.success).length;
    const tr = document.createElement("tr");
    const th = document.createElement("th"); th.scope="row"; th.textContent=title; tr.append(th);
    for(const color of ["red","yellow","green"]){
      const td=document.createElement("td");
      td.textContent=group.filter(row=>row.lifted.includes(color)).length+" / "+group.length;
      tr.append(td);
    }
    body.append(tr);
  }
  selectSeed(selectedSeed);
}
picker.addEventListener("change",selectCheckpoint);
selectCheckpoint();
