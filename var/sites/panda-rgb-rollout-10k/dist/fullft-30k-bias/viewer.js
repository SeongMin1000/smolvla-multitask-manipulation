const el=id=>document.getElementById(id);
const clips=window.placementClips||[];
const video=el('video');
const words={red:'빨강',green:'초록'};
let current=null, filter='all', objectUrl=null, request=null;
function sync(){
 if(!current)return;
 const f=Math.max(0,Math.min(current.frames-1,Math.floor(video.currentTime*20+.00001)));
 const y=current.y[f];
 el('pos').textContent=(y>0?'+':'')+y.toFixed(1)+' mm';
 el('marker').setAttribute('cx',Math.max(18,Math.min(582,300+y*2.35)));
 const dt=(f-current.openingFrame)/20;
 el('clock').textContent='열림 기준 '+(dt===0?'0.00':(dt>0?'+':'')+dt.toFixed(2))+'초';
}
function refresh(){
 const list=el('list');list.replaceChildren();
 clips.filter(c=>filter==='all'||c.color===filter).forEach(c=>{
  const btn=document.createElement('button');btn.className='item';btn.type='button';
  btn.setAttribute('aria-current',String(c.id===current?.id));btn.onclick=()=>select(c);
  const img=document.createElement('img');img.src='media/'+c.id+'.jpg';img.alt='';img.loading='lazy';
  const span=document.createElement('span');span.textContent=words[c.color]+' · 배치 '+c.seed+(c.source==='trace'?' · 궤적':'');
  const off=document.createElement('b');off.textContent=c.offset.toFixed(1)+' mm';
  btn.append(img,span,off);list.append(btn);
 });
 document.querySelectorAll('[data-filter]').forEach(b=>b.setAttribute('aria-pressed',String(b.dataset.filter===filter)));
}
async function select(c){
 if(request)request.abort();const ownRequest=new AbortController();request=ownRequest;
 current=c;video.pause();video.removeAttribute('src');video.load();if(objectUrl)URL.revokeObjectURL(objectUrl);objectUrl=null;el('error').textContent='';video.poster='media/'+c.id+'.jpg';
 el('title').textContent=words[c.color]+' · 배치 '+c.seed;el('stamp').textContent=(c.color==='red'?'왼쪽':'오른쪽')+' 슬롯 · '+(c.source==='trace'?'원본 좌표 재생':'카메라 재생');
 document.querySelector('.camlabels').firstElementChild.textContent=c.source==='trace'?'원본 궤적 · 위에서 보기':'외부 카메라';
 document.querySelector('.camlabels').lastElementChild.textContent=c.source==='trace'?'원본 궤적 · 높이 보기':'손목 카메라';
 el('offset').textContent=c.offset.toFixed(2)+' mm';el('placed').textContent=c.placed?'성공':'실패';el('success').textContent=c.success?'완주':'미완주';
 el('marker').setAttribute('fill',c.color==='red'?'#be4436':'#247754');el('target').setAttribute('d','M'+(c.color==='red'?112:488)+' 9v41');
 const url=new URL(location.href);url.searchParams.set('clip',c.id);history.replaceState(null,'',url);sync();refresh();
 try{const result=await fetch('media/'+c.id+'.mp4',{signal:ownRequest.signal});if(!result.ok)throw Error(result.status);const blob=await result.blob();if(request!==ownRequest)return;objectUrl=URL.createObjectURL(blob);video.src=objectUrl;}catch(e){if(!ownRequest.signal.aborted)el('error').textContent='영상을 불러오지 못했어.';}
}
function play(){video.play().catch(()=>{el('error').textContent='재생 버튼을 눌러줘.';});}
el('start').onclick=()=>{video.currentTime=0;play();};
el('open').onclick=()=>{video.pause();video.currentTime=(current.openingFrame+.1)/20;};
video.addEventListener('error',()=>{el('error').textContent='영상을 불러오지 못했어.';});
['timeupdate','seeked','loadedmetadata'].forEach(e=>video.addEventListener(e,sync));
if('requestVideoFrameCallback' in video){
 function update(){sync();video.requestVideoFrameCallback(update);}video.requestVideoFrameCallback(update);
}
document.querySelectorAll('[data-filter]').forEach(b=>b.onclick=()=>{
 filter=b.dataset.filter;
 if(filter!=='all'&&current.color!==filter) select(clips.find(c=>c.color===filter)); else refresh();
});
if(clips.length){
 el('summary').textContent='Task 1 · 정상 파지 순서에서 빨강·초록을 슬롯 중심보다 중앙 쪽에서 놓은 '+clips.length+'장면 · 미학습 배치 '+new Set(clips.map(c=>c.seed)).size+'개';
 select(clips.find(c=>c.id===new URLSearchParams(location.search).get('clip'))||clips.find(c=>c.id==='151-green')||clips[0]);
}
