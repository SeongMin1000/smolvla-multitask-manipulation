const element = id => document.getElementById(id);
const layout = element('layout');
const camera = element('camera');
const film = element('film');
const colors = {red:'빨강',yellow:'노랑',green:'초록'};
const phases = {grasp:'파지',place:'놓기 접근',release:'그리퍼 열기'};
let current = samples[0];
let pending = null;
const time = t => Math.floor(t/60)+':'+(t%60).toFixed(1).padStart(4,'0');
samples.forEach((sample,i) => {
  const order=sample.order ? ' · '+sample.order.map(c=>colors[c]).join(' / ') : '';
  layout.add(new Option('배치 '+String(i+1).padStart(2,'0')+order,i));
});
function updateClock(){
  element('clock').textContent = time(film.currentTime||0)+' / '+time(current.duration);
}
function setSource(preserve){
  const t = preserve ? (pending?.time ?? film.currentTime) : 0;
  const play = preserve && (pending?.play ?? !film.paused);
  film.pause();
  current = samples[Number(layout.value)];
  const base = 'media/layout-'+current.seed+'-camera-'+camera.value;
  pending = {time:t,play};
  film.poster=base+'.jpg';
  film.src=base+'.mp4';
  element('direct').href=base+'.mp4';
  element('status').textContent='';
  current.episodes.forEach((ep,i)=>{
    element('ep'+i).textContent='EP '+String(ep.index).padStart(2,'0');
    element('prompt'+i).textContent=ep.prompt;
  });
  const markers=element('markers');
  markers.replaceChildren();
  for(const item of current.markers){
    const row=document.createElement('div'); row.className='row';
    const color=document.createElement('b');
    const dot=document.createElement('i');dot.className='dot '+item.color;
    color.append(dot,colors[item.color]);row.append(color);
    for(const [key,label] of Object.entries(phases)){
      const button=document.createElement('button');
      button.type='button';button.textContent=label;
      button.title=colors[item.color]+' '+label+' · '+time(item[key]);
      button.setAttribute('aria-label',button.title);
      button.onclick=()=>{
        if(pending) pending={time:item[key],play:true};
        else {film.currentTime=item[key];film.play().catch(()=>{});}
      };
      row.append(button);
    }
    markers.append(row);
  }
  element('spec').textContent=current.fps+' Hz · 에피소드당 '+current.frames.toLocaleString('ko-KR')+'프레임';
  updateClock();
}
film.addEventListener('loadedmetadata',()=>{
  if(!pending)return;
  const next=pending;pending=null;
  film.currentTime=Math.min(next.time,film.duration);
  film.playbackRate=Number(element('speed').value);
  if(next.play)film.play().catch(()=>{});
  updateClock();
});
film.addEventListener('timeupdate',updateClock);
film.addEventListener('error',()=>{element('status').textContent='영상을 불러오지 못했어요. 영상 파일 링크를 열어 주세요.'});
layout.onchange=()=>setSource(false);
camera.onchange=()=>setSource(true);
element('speed').onchange=()=>{film.playbackRate=Number(element('speed').value)};
setSource(false);
