const $=s=>document.querySelector(s), names={left:'왼쪽',center:'가운데',right:'오른쪽'};
const slots=Object.keys(names), rows=window.episodes, ids=[...new Set(rows.map(r=>r.id))];
let id=Number(location.hash.slice(1)); if(!ids.includes(id))id=6;
const eligible=r=>r.success||($('#filter').value==='placed'&&r.placed);
function videos(){return Array.from(document.querySelectorAll('video'))}
function syncLabel(){$('#sync').textContent=videos().some(v=>!v.paused)?'함께 일시정지':'함께 재생'}
let fetches=new AbortController(), blobs=[];
async function attachMovie(v,src,signal){
 if(location.protocol==="file:"){v.src=src;return}
 try{
  const response=await fetch(src,{signal});
  if(!response.ok)throw Error("MP4 "+response.status);
  const data=await response.blob();if(signal.aborted)return;
  const url=URL.createObjectURL(data);blobs.push(url);v.src=url;
 }catch(e){if(!signal.aborted)v.src=src}
}
function render(){
 fetches.abort();fetches=new AbortController();
 videos().forEach(v=>v.pause());blobs.forEach(u=>URL.revokeObjectURL(u));blobs=[];
 const box=$('#layouts');box.replaceChildren();
 for(const i of ids){const items=rows.filter(r=>r.id===i);const btn=document.createElement('button');btn.textContent=String(i).padStart(2,'0');btn.className=i===id?'chosen':'';btn.setAttribute('aria-pressed',i===id);btn.setAttribute('aria-label','배치 '+i+' · '+items.filter(eligible).length+'개');let bar=document.createElement('span');bar.className='bar';bar.setAttribute('aria-hidden','true');for(const r of items){let mark=document.createElement('i');if(eligible(r))mark.className='yes';bar.append(mark)}btn.append(bar);btn.onclick=()=>{id=i;history.replaceState(null,'','#'+i);render()};box.append(btn)}
 $('#title').textContent='배치 '+String(id).padStart(2,'0');$('#cards').replaceChildren();
 let count=0;
 for(const t of slots){const r=rows.find(r=>r.id===id&&r.task===t), a=document.createElement('article');let active=eligible(r)&&r.clip;
 const status=r.success?'배치·복귀 성공':r.placed?'배치 성공 · 복귀 실패':'배치 실패';
 a.innerHTML='<div class="info"><h3>'+names[t]+' 지시</h3><span class="outcome '+(r.success?'':'muted')+'">'+status+'</span></div>';
 if(active){
  count++;const v=document.createElement('video');v.setAttribute('playsinline','');v.controls=true;v.preload='metadata';v.muted=true;attachMovie(v,r.clip.src,fetches.signal);v.poster=r.poster;v.setAttribute('aria-label','배치 '+id+' '+names[t]+' 지시');v.onplay=v.onpause=v.onended=syncLabel;
  const media=document.createElement('div');media.className='media';media.append(v);a.append(media);
  const foot=document.createElement('div');foot.className='foot';const dist=Math.abs(r.lateral).toFixed(1);foot.textContent='좌우 오차 '+(r.lateral>=0?'오른쪽 ':'왼쪽 ')+dist+' mm';const link=document.createElement('a');link.href=r.clip.src;link.textContent='영상 크게 보기';foot.append(link);a.append(foot);
  if(r.note){const note=document.createElement('p');note.className='note';note.textContent=r.note;a.append(note)}
 }else{const e=document.createElement('div');e.className='empty';e.textContent=r.placed?'복귀 실패까지 포함하면 볼 수 있습니다':'성공 영상 없음';a.append(e)}
 $('#cards').append(a)}
 $('#scope').textContent='선택한 배치의 영상 '+count+'개';for(const b of document.querySelectorAll('.actions button'))b.disabled=count===0;syncLabel()
}
$('#filter').onchange=render;
$('#sync').onclick=async()=>{const vs=videos();if(vs.some(v=>!v.paused)){vs.forEach(v=>v.pause());return}const start=Math.min(...vs.map(v=>v.currentTime));const t=vs.some(v=>v.ended)?0:start;await Promise.allSettled(vs.map(v=>{v.currentTime=t;return v.play()}));syncLabel()};
function seek(v,end){v.pause();const apply=()=>{v.currentTime=end?Math.max(0,v.duration-.055):0};if(v.readyState>=1)apply();else v.addEventListener('loadedmetadata',apply,{once:true})}
$('#last').onclick=()=>videos().forEach(v=>seek(v,true));$('#restart').onclick=()=>videos().forEach(v=>seek(v,false));
render();
