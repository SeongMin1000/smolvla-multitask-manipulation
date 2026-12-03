'use strict';
const D=window.PANDA, $=s=>document.querySelector(s), names={left:'왼쪽',center:'가운데',right:'오른쪽'};
const sel=$('#layout'),cards=$('#cards'),slider=$('#seek'),play=$('#play');
let idx=0, tick=0, playing=false, generation=0;
const f=(x,n=2)=>Number(x).toFixed(n), signed=x=>(x>0?'+':'')+f(x);
const videos=()=>Array.from(cards.querySelectorAll('video'));
$('#success').innerHTML=D.rows.flatMap(l=>l.runs).filter(r=>r.success).length+'<small> / 75회</small>';
$('#layouts').innerHTML=D.rows.length+'<small>개</small>';
$('#nearest').innerHTML=f(D.rows.reduce((a,r)=>a+r.near,0)/D.rows.length)+'<small>mm</small>';
D.rows.forEach((l,i)=>sel.add(new Option('배치 '+String(l.id).padStart(2,'0'),i)));
const all=D.rows.flatMap(l=>l.runs), recorded=all.filter(r=>r.replay);
$('#audit').textContent='재실행 대조 결과 · 초기 관측 해시 일치 '+recorded.filter(r=>r.replay.initial_match).length+'/'+all.length+'회 · 완주/배치 판정 일치 '+recorded.filter(r=>r.replay.outcome_match).length+'/'+all.length+'회 · 종료 스텝 일치 '+recorded.filter(r=>r.replay.step_delta===0).length+'/'+all.length+'회.';

function pause(){playing=false;cancelAnimationFrame(tick);videos().forEach(v=>v.pause());play.textContent='▶ 함께 재생';}
function timeline(){const vs=videos(),t=Math.max(0,...vs.map(v=>v.currentTime));slider.value=t;$('#time').textContent=f(t,1)+' s';if(playing && vs.every(v=>v.ended||v.currentTime>=v.duration-.05)){pause();return;}if(playing)tick=requestAnimationFrame(timeline);}
function seek(t){videos().forEach(v=>{if(v.readyState)v.currentTime=Math.min(t,v.duration||t);});slider.value=t;$('#time').textContent=f(t,1)+' s';}
function select(i){
  pause();idx=i;generation++;const l=D.rows[i];sel.value=i;
  $('#prev').disabled=i===0;$('#next').disabled=i===D.rows.length-1;
  const number=String(l.id).padStart(2,'0');$('#layoutTitle').textContent='배치 '+number;
  $('#coord').textContent='X '+f(l.xy[0])+' · Y '+f(l.xy[1])+' mm';
  cards.innerHTML=l.runs.map(r=>'<article><div class="vidhead"><b>'+names[r.task]+' 칸</b><span class="ok">'+(r.success?'✓ 완주':'미완주')+'</span></div><div class="viewport"><video preload="metadata" playsinline muted poster="media/'+number+'-poster.jpg" aria-label="배치 '+number+' '+names[r.task]+' 지시 재실행" src="media/'+number+'-'+r.task+'.mp4"></video><button class="expand" data-task="'+r.task+'" aria-label="'+names[r.task]+' 영상 확대">확대</button></div><div class="metrics"><span>평면 오차 <strong>'+f(r.xy)+' mm</strong></span><span>좌우 <strong>'+signed(r.lateral)+' mm</strong></span><span>완주 <strong>'+f(r.steps/20,2)+' s</strong></span></div></article>').join('');
  slider.max=Math.max(...l.runs.map(r=>r.steps/20));slider.value=0;$('#time').textContent='0.0 s';
  const run=generation;
  videos().forEach(v=>{v.playbackRate=Number($('#speed').value);
    v.addEventListener('loadedmetadata',()=>{if(run!==generation)return;const known=videos().map(x=>x.duration);if(known.every(Number.isFinite))slider.max=Math.max(...known);});
    v.addEventListener('error',()=>{if(run===generation){pause();$('#filmState').textContent='영상 파일을 불러오지 못했어. 페이지를 다시 열어줘.';}});
  });
  const matches=l.runs.filter(r=>r.replay?.outcome_match).length;
  const drifts=l.runs.filter(r=>r.replay).map(r=>r.replay.endpoint_delta_mm);
  $('#filmState').textContent='공식 평가와 재실행의 판정 일치 '+matches+'/3회'+(drifts.length?' · 최종 블록 위치 차이 최대 '+f(Math.max(...drifts),3)+' mm':'');
  $('#mapTitle').textContent='평가 배치 '+number;
  const details=[['블록 시작 X / Y',f(l.xy[0])+' / '+f(l.xy[1])+' mm'],['가장 가까운 학습 배치',String(l.nearId).padStart(2,'0')],['두 시작점 사이 거리',f(l.near)+' mm']];
  $('#mapDetails').innerHTML=details.map(([k,v])=>'<div><dt>'+k+'</dt><dd>'+v+'</dd></div>').join('');
  plot();
}
sel.addEventListener('change',()=>select(+sel.value));$('#prev').onclick=()=>select(idx-1);$('#next').onclick=()=>select(idx+1);
play.onclick=async()=>{if(playing){pause();return;}const vs=videos(),current=generation;
  if(vs.every(v=>v.ended||v.currentTime>=v.duration-.05))seek(0);
  try{await Promise.all(vs.filter(v=>!v.ended).map(v=>v.play()));if(current!==generation)return;playing=true;play.textContent='Ⅱ 일시정지';timeline();}
  catch{if(current===generation){pause();$('#filmState').textContent='영상을 불러온 뒤 재생을 다시 눌러줘.';}}
};
$('#restart').onclick=()=>{pause();seek(0);};slider.oninput=()=>seek(+slider.value);
$('#last').onclick=()=>{pause();seek(Number(slider.max));};
$('#speed').onchange=()=>videos().forEach(v=>v.playbackRate=+$('#speed').value);
function camera(wrist){cards.classList.toggle('wrist',wrist);$('#ext').setAttribute('aria-pressed',!wrist);$('#wrist').setAttribute('aria-pressed',wrist);}
$('#ext').onclick=()=>camera(false);$('#wrist').onclick=()=>camera(true);
function plot(){
  const svg=$('#plot'),ns='http://www.w3.org/2000/svg';svg.replaceChildren();
  const add=(tag,attrs,txt)=>{const e=document.createElementNS(ns,tag);for(const [k,v] of Object.entries(attrs))e.setAttribute(k,v);if(txt!==undefined)e.textContent=txt;svg.appendChild(e);return e;};
  const x=t=>65+(t-90)*6,y=t=>237-(t+22)*4.7;
  for(let t=95;t<=135;t+=10){add('line',{x1:x(t),x2:x(t),y1:23,y2:236,stroke:'#e2e8ef'});add('text',{x:x(t),y:251,'text-anchor':'middle',fill:'#52677b','font-size':12},t);}
  for(let t=-20;t<=20;t+=10){add('line',{x1:65,x2:366,y1:y(t),y2:y(t),stroke:'#e2e8ef'});add('text',{x:57,y:y(t)+4,'text-anchor':'end',fill:'#52677b','font-size':12},t);}
  add('text',{x:55,y:15,'font-size':13,fill:'#344b62'},'Y (mm)');add('text',{x:367,y:252,'font-size':13,fill:'#344b62'},'X (mm)');
  D.train.forEach(t=>add('circle',{cx:x(t.xy[0]),cy:y(t.xy[1]),r:3.4,fill:'#8497a9'}));
  const l=D.rows[idx],n=D.train.find(t=>t.id===l.nearId);add('line',{x1:x(n.xy[0]),y1:y(n.xy[1]),x2:x(l.xy[0]),y2:y(l.xy[1]),stroke:'#d17a18','stroke-width':2});
  D.rows.forEach((l,i)=>{const p=add('circle',{cx:x(l.xy[0]),cy:y(l.xy[1]),r:i===idx?6.8:4.4,fill:i===idx?'#164186':'#367ae3',stroke:i===idx?'#eda52d':'white','stroke-width':i===idx?3:1,class:'point',role:'button',tabindex:'0','aria-label':'평가 배치 '+l.id,'aria-pressed':String(i===idx)});p.onclick=()=>select(i);p.onkeydown=e=>{if(e.key==='Enter'||e.key===' '){e.preventDefault();select(i);svg.querySelectorAll('.point')[i].focus();}};});
}
select(0);

cards.addEventListener('click',e=>{
 const button=e.target.closest('button.expand');if(!button)return;
 const v=button.previousElementSibling,when=v.currentTime;pause();
 const dialog=$('#detail'),v2=document.createElement('video');v2.controls=true;v2.muted=true;v2.playsInline=true;
 v2.onloadedmetadata=()=>{v2.currentTime=when;};v2.src=v.currentSrc||v.src;
 $('#large').replaceChildren(v2);$('#zoomtitle').textContent='배치 '+String(D.rows[idx].id).padStart(2,'0')+' · '+names[button.dataset.task]+' 지시';dialog.showModal();
});
$('#close').onclick=()=>$('#detail').close();
$('#detail').onclose=()=>{const v=$('#large video');if(v)v.pause();$('#large').replaceChildren();};
