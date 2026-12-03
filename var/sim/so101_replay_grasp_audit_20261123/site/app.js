"use strict";
const $ = id => document.getElementById(id);
const all = window.audit.cases;
const colors = {red:["빨강","#b84743"],yellow:["노랑","#dbb33c"],wood:["나무","#ac8860"],green:["초록","#43764b"],blue:["파랑","#466b9b"]};
const names = {none:"접촉 없음",single:"양쪽 동시 접촉 없음",ground:"양쪽 접촉 후 미상승",success:"안정 파지 성공"};
const contact = ["접촉 없음","고정 손끝만 접촉","움직이는 손끝만 접촉","양쪽 동시 접촉"];
const palette = ["#8b7065","#147960","#7861a2"];
const video = $("video");
let selected, camera = "top", pendingTime = 0, pendingPlay = false;
const ep = r => "EP " + String(r.episode).padStart(3,"0");
const shiftOK = r => r.sens.find(([, , n]) => n>=10);
const t0 = r => Math.floor(r.start/3)/10;
const signed = n => n>0 ? "+"+n : String(n);
const shiftText = (x,y) => x ? "X " + signed(x) + " mm" : "Y " + signed(y) + " mm";
const median = values => {
    const s = values.slice().sort((a,b)=>a-b);
    return (s[Math.floor((s.length-1)/2)] + s[Math.floor(s.length/2)])/2;
};
function match(r) {
    if ($("task").value && String(r.task)!==$("task").value) return false;
    switch ($("kind").value) {
        case "fail": return r.category!=="success";
        case "middle": return r.category!=="success" && r.order>1;
        case "prior": return r.category!=="success" && r.priorSuccess;
        case "shift": return Boolean(shiftOK(r));
        default: return r.category===$("kind").value;
    }
}
function listRows(requested) {
    const filtered=all.filter(match);
    const next=filtered.find(r=>r.id===requested) || filtered[0];
    const list=$("list");
    list.replaceChildren();
    $("listCount").textContent=filtered.length+"개 사례";
    $("empty").hidden=Boolean(next);
    $("casePane").hidden=!next;
    for (const r of filtered) {
        const button=document.createElement("button");
        button.className="row"; button.dataset.id=r.id;
        button.setAttribute("aria-current",String(next.id===r.id));
        const main=document.createElement("span"),dot=document.createElement("i"),small=document.createElement("small");
        main.className="rowMain";dot.className="dot";dot.style.background=colors[r.color][1];
        main.append(dot,ep(r)+" · "+colors[r.color][0]);small.textContent="T"+r.task+" · "+r.order+"번째";
        button.append(main,small);button.onclick=()=>listRows(r.id);list.append(button);
    }
    if (!next) {video.pause();selected=null;return;}
    if (selected?.id===next.id) return;
    selected=next; camera="top";
    history.replaceState(null,"","#"+next.id);
    $("eyebrow").textContent="Task "+next.task+(next.task===1?" · 슬롯 배치":" · 중앙 적층")+"　/　5개 중 "+next.order+"번째";
    $("caseTitle").textContent=ep(next)+" · "+colors[next.color][0];$("status").textContent=names[next.category];
    const win=next.series.filter(v=>v[0]>=next.close+6 && v[0]<=next.close+18);
    const feedback=i=>median(win.map(v=>v[i])).toFixed(1);
    $("caseStory").textContent=(next.priorSuccess?"이 에피소드에서 앞선 블록의 파지는 성공했다. ":"")+"닫기 명령 0.2~0.6초 뒤 집게 벌어짐의 중앙값은 실물 "+feedback(2)+", 시뮬 "+feedback(3)+"이었다. 시뮬 블록 중심의 최고 높이는 "+next.peak.toFixed(1)+" mm였고, 양쪽 집게가 함께 닿은 기록은 "+next.bothFrames+"프레임이었다.";
    $("jumpTouch").disabled=next.firstContact==null;
    $("shiftDetails").hidden=!next.sens.length;
    $("shiftDetails").open=false;
    const tiles=next.sens.filter(([x,y])=>x||y).map(([x,y,n])=>{
        const box=document.createElement("div");
        box.textContent=shiftText(x,y)+" · "+n+"프레임"+(n>=10?" ✓":"");
        if(n>=10)box.className="ok";
        return box;
    });
    $("shifts").replaceChildren(...tiles);
    openMovie("top",true); draw();
}
function openMovie(mode,newCase=false) {
    const r=selected, shift=shiftOK(r);
    if (mode==="shift"&&!shift) return;
    if (!newCase && mode===camera) return;
    pendingTime=newCase?0:video.currentTime || 0; pendingPlay=!newCase&&!video.paused;
    camera=mode;
    document.querySelectorAll("[data-cam]").forEach(b=>{
        b.disabled=b.dataset.cam==="shift"&&!shift;
        b.setAttribute("aria-pressed",String(b.dataset.cam===mode));
        if(b.dataset.cam==="shift") b.title=shift?"같은 명령의 배치 비교":"위치 이동으로 파지가 성공한 사례에서 볼 수 있다";
    });
    $("leftCam").textContent=mode==="shift"?"시뮬 · 원래 배치":"실물 시연";
    $("rightCam").textContent=mode==="shift"?"시뮬 · 블록 "+shiftText(shift[0],shift[1]):"MuJoCo · 기록 명령 재생";
    if(mode==="top")video.poster="media/"+r.id+".jpg"; else video.removeAttribute("poster");
    video.src="media/"+r.id+"_"+mode+".mp4";video.load();
}
video.addEventListener("loadedmetadata",()=>{
    video.playbackRate=Number($("speed").value);
    video.currentTime=Math.max(0,Math.min(pendingTime,video.duration-.02));
    if(pendingPlay)video.play().catch(()=>{});
    pendingPlay=false;draw();
});
function seekFrame(f) {
    if(f==null||!selected) return;
    video.pause();
    const t=Math.max(0,f/30-t0(selected));
    if(video.readyState)video.currentTime=Math.min(t,video.duration-.025);else pendingTime=t;
    draw();
}
const canvas=$("trace");
let chartWidth=0;
function draw() {
    if(!selected||!canvas.clientWidth)return;
    const r=selected, series=r.series, height=$("traceType").value==="height";
    const labels=height?["시뮬 블록 중심","파지 기준 35 mm"]:["기록 명령","실물 집게","시뮬 집게"];
    const swatches=height?[palette[1],"#a07449"]:palette;
    const legendKey=height?"height":"grip";
    if($("traceLegend").dataset.key!==legendKey){
        $("traceLegend").dataset.key=legendKey;
        $("traceLegend").replaceChildren(...labels.map((v,i)=>{
            const s=document.createElement("span"),b=document.createElement("b");b.style.background=swatches[i];s.append(b,v);return s;
        }));
    }
    const box=canvas.getBoundingClientRect(), w=box.width,h=box.height,dpr=window.devicePixelRatio||1;
    if(canvas.width!==Math.round(w*dpr)||canvas.height!==Math.round(h*dpr)){canvas.width=Math.round(w*dpr);canvas.height=Math.round(h*dpr);}
    chartWidth=w;
    const ctx=canvas.getContext("2d");ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,w,h);
    const left=33,right=w-10,top=12,bottom=h-24;
    const max=height?Math.ceil(Math.max(40,...series.map(a=>a[4]))/20)*20:Math.max(50,Math.ceil(Math.max(...series.map(a=>Math.max(a[1],a[2],a[3])))/10)*10);
    const x=f=>left+(right-left)*(f-r.start)/(r.stop-r.start), y=n=>bottom-(bottom-top)*n/max;
    ctx.font="11px sans-serif";ctx.textAlign="right";ctx.fillStyle="#50625b";ctx.lineWidth=1;
    for(const level of [0,max/2,max]){
        ctx.strokeStyle="#dde3dc";ctx.beginPath();ctx.moveTo(left,y(level));ctx.lineTo(right,y(level));ctx.stroke();
        ctx.fillText(level, left-5,y(level)+4);
    }
    if(height){ctx.strokeStyle=swatches[1];ctx.setLineDash([5,4]);ctx.beginPath();ctx.moveTo(left,y(35));ctx.lineTo(right,y(35));ctx.stroke();ctx.setLineDash([]);}
    for(const [col,color] of height?[[4,palette[1]]]:[[1,palette[0]],[2,palette[1]],[3,palette[2]]]){
        ctx.strokeStyle=color;ctx.lineWidth=2;ctx.beginPath();series.forEach((s,i)=>i?ctx.lineTo(x(s[0]),y(s[col])):ctx.moveTo(x(s[0]),y(s[col])));ctx.stroke();
    }
    const f=Math.max(r.start,Math.min(r.stop,Math.round((t0(r)+(video.currentTime||0))*30)));
    const current=series[f-r.start];
    ctx.strokeStyle="#203f35";ctx.lineWidth=1;ctx.beginPath();ctx.moveTo(x(f),top);ctx.lineTo(x(f),bottom);ctx.stroke();
    ctx.fillStyle="#52625d";ctx.textAlign="left";ctx.fillText((r.start/30).toFixed(1)+"초",left,h-6);
    ctx.textAlign="right";ctx.fillText((r.stop/30).toFixed(1)+"초",right,h-6);
    $("readout").textContent="시연 "+(f/30).toFixed(2)+"초 · "+contact[current[5]]+" · 블록 중심 "+current[4].toFixed(1)+" mm · 집게 벌어짐  실물 "+current[2].toFixed(1)+" / 시뮬 "+current[3].toFixed(1);
}
canvas.addEventListener("click",e=>{if(selected){const f=(e.clientX-canvas.getBoundingClientRect().left-33)/(chartWidth-43);seekFrame(selected.start+Math.max(0,Math.min(1,f))*(selected.stop-selected.start));}});
document.querySelectorAll("[data-cam]").forEach(b=>b.onclick=()=>openMovie(b.dataset.cam));
$("jumpClose").onclick=()=>seekFrame(selected.close);$("jumpTouch").onclick=()=>seekFrame(selected.firstContact);$("jumpPeak").onclick=()=>seekFrame(selected.peakFrame);
$("speed").onchange=()=>video.playbackRate=Number($("speed").value);
$("traceType").onchange=draw;
for(const n of ["timeupdate","seeked","loadeddata"])video.addEventListener(n,draw);
new ResizeObserver(draw).observe(canvas);
$("task").onchange=$("kind").onchange=()=>listRows(selected?.id);
function openHash(){
    const r=all.find(v=>v.id===location.hash.slice(1));
    if(r&&!match(r)){ $("task").value="";$("kind").value=r.category==="success"?"success":"fail"; }
    listRows(r?.id);
}
window.addEventListener("hashchange",openHash);openHash();
