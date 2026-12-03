"use strict";
const gallery = document.querySelector("#gallery");
const controls = ["step","task","result"].map(id => document.getElementById(id));
const taskName = {slot:"슬롯 배치",stack:"중앙 적층"};
const url = new URL(location.href);
const clipKey = row => [row.step, row.seed, row.task].join("-");
const clip = videos.find(row => clipKey(row) === url.searchParams.get("clip"));
const releasePlayers = [];
function timestamp(seconds) {
  return Math.floor(seconds / 60) + ":" + String(Math.floor(seconds % 60)).padStart(2, "0");
}
function attachPlayer(card, row, media, initialTime) {
  const player = card.querySelector("video");
  const slider = card.querySelector(".scrub");
  const clock = card.querySelector(".clock");
  const rate = card.querySelector(".rate");
  const play = card.querySelector(".toggle");
  const error = card.querySelector(".play-error");
  const link = card.querySelector(".file");
  const controller = new AbortController();
  let ready, blobUrl, wantPlay = false, seekingTo = null;
  slider.max = row.seconds;
  function display(t) {
    slider.value = t;
    clock.textContent = timestamp(t) + " / " + timestamp(row.seconds);
    slider.setAttribute("aria-valuetext", clock.textContent);
    link.href = "?clip=" + clipKey(row) + "&t=" + Number(t).toFixed(2);
  }
  function load() {
    if (!ready) ready = (async () => {
      // Buffer just the selected clip so seeking works on the local server without HTTP Range.
      const response = await fetch(media + ".mp4", {signal:controller.signal});
      if (!response.ok) throw Error("media");
      const blob = await response.blob();
      if (controller.signal.aborted) throw new DOMException("Aborted", "AbortError");
      blobUrl = URL.createObjectURL(blob);
      await new Promise((resolve, reject) => {
        player.onloadedmetadata = resolve;
        player.onerror = reject;
        player.src = blobUrl;
        player.load();
      });
      player.playbackRate = Number(rate.value);
    })().catch(err => {
      ready = null;
      if (!controller.signal.aborted) {
        error.textContent = "영상을 열 수 없습니다. 재생을 눌러 다시 시도하세요.";
        error.hidden = false;
      }
      throw err;
    });
    return ready;
  }
  async function seek(t) {
    seekingTo = Math.max(0, Math.min(row.seconds, t));
    display(seekingTo);
    try {
      await load();
      if (seekingTo !== null) {
        player.currentTime = seekingTo;
        seekingTo = null;
      }
    } catch { /* load displays the error */ }
  }
  async function toggle() {
    wantPlay = !wantPlay;
    if (!wantPlay) { player.pause(); return; }
    error.hidden = true;
    try {
      await load();
      if (wantPlay) await player.play();
    } catch {
      wantPlay = false;
    }
  }
  slider.oninput = () => seek(Number(slider.value));
  rate.onchange = () => { player.playbackRate = Number(rate.value); };
  player.ontimeupdate = () => {
    if (seekingTo === null && !player.seeking) display(player.currentTime);
  };
  player.onplay = () => { play.textContent = "일시정지"; };
  player.onpause = player.onended = () => { wantPlay = false; play.textContent = "재생"; };
  play.onclick = player.onclick = toggle;
  releasePlayers.push(() => {
    controller.abort();
    player.pause();
    if (blobUrl) URL.revokeObjectURL(blobUrl);
  });
  display(0);
  if (initialTime > 0) seek(initialTime);
}
function render() {
  const [step,task,result] = controls.map(select => select.value);
  releasePlayers.splice(0).forEach(release => release());
  const rows = clip ? [clip] : videos.filter(row =>
    (step === "all" || Number(step) === row.step) &&
    (task === "all" || task === row.task) &&
    (result === "all" || (result === "success") === row.success));
  const cards = document.createDocumentFragment();
  for (const row of rows) {
    const folder = "../fullft-" + row.step + "k/";
    const media = folder + "media/" + row.seed + "-" + row.task;
    const title = (row.step / 10) + "만 · " + taskName[row.task] + " · 시드 " + row.seed;
    const card = document.querySelector("#card").content.cloneNode(true);
    card.querySelector("h2").textContent = title;
    const badge = card.querySelector(".outcome");
    badge.textContent = row.success ? "완주" : "미완주";
    badge.classList.toggle("success", row.success);
    const player = card.querySelector("video");
    player.setAttribute("aria-label", title);
    player.poster = media + ".jpg";
    attachPlayer(card, row, media, clip ? Number(url.searchParams.get("t")) : 0);
    if (clip) card.querySelector(".file").hidden = true;
    card.querySelector(".trace").href = folder + "original.html?seed=" + row.seed;
    cards.append(card);
  }
  gallery.replaceChildren(cards);
  document.querySelector("#count").textContent = rows.length + "편 / 전체 " + videos.length + "편";
}
if (clip) {
  document.querySelector(".tools").hidden = true;
  document.querySelector(".gallery-link").hidden = false;
  gallery.classList.add("single");
}
for (const control of controls) {
  const value = url.searchParams.get(control.id);
  if ([...control.options].some(option => option.value === value)) control.value = value;
  control.addEventListener("change", () => {
    if (control.value === "all") url.searchParams.delete(control.id);
    else url.searchParams.set(control.id, control.value);
    history.replaceState(null, "", url);
    render();
  });
}
render();
