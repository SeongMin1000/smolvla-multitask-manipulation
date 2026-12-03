"""Publish verified pairs from the evaluation being filmed."""
import json
import sys
import time
from pathlib import Path

dist = Path("var/sites/panda-rgb-rollout-10k/dist")
old = dist / "fullft-100k"
evaluation = Path("/mnt/sda1/lerobot_experiments/panda_rgb150_full_ft_100k_20261201/heldout_156_185")
expert_only = "--expert-only" in sys.argv[1:]
if expert_only:
    evaluation = evaluation.parents[1] / "panda_rgb150_expert_only_100k_20261130" / evaluation.name
site = evaluation / "site"

def publish(name, contents):
    temp = site / (name + ".tmp")
    temp.write_text(contents)
    temp.replace(site / name)

for filename in ("index.html", "original.html"):
    page = (old / filename).read_text()
    page = (page.replace("126~155", "156~185").replace("10만 스텝 롤아웃", "10만 스텝 · 새 배치 평가")
            .replace('../100k/">Expert-only 10만 보기', '../fullft-100k/?seed=155">이전 30개 배치')
            .replace("카메라 재촬영", "롤아웃 영상").replace("원 평가 좌표 재생", "같은 실행의 좌표 재생")
            .replace("원 평가 기준", "평가 결과").replace("원 평가에서", "이번 실행에서")
            .replace("같은 10만 모델과 시드로 다시 촬영한 영상입니다. 완주 수와 배치 필터는 원 평가 기준입니다.",
                     "시드 156~185에서 슬롯과 적층을 각각 한 번씩 실행했습니다. 영상과 좌표는 같은 실행에서 기록했습니다.")
            .replace("같은 10만 모델과 시드로 다시 촬영한 영상입니다. 완주 수와 배치 필터는 평가 결과입니다.",
                     "시드 156~185에서 슬롯과 적층을 각각 한 번씩 실행했습니다. 영상과 좌표는 같은 실행에서 기록했습니다.")
            .replace("영상은 원 평가와 같은 100,000스텝 체크포인트와 시드로 다시 실행해 촬영했다.", "100,000스텝 체크포인트로 실행하면서 동시에 촬영했다.")
            .replace('src="../100k/app.js"', 'src="app.js"').replace('src="../100k/trace.js"', 'src="trace.js"')
            .replace('<script defer src="catalog.js"></script>', '').replace('재촬영에서 달라진 항목', '평가 결과'))
    if expert_only:
        page = page.replace("풀파인튜닝", "Expert-only").replace(
            '<a href="../fullft-100k/?seed=155">이전 30개 배치',
            '<a id="compare-model" href="../fullft-100k-new30/">같은 배치의 풀파인튜닝 영상'
        )
    publish(filename, page)
app = (dist / "100k/app.js").read_text()
app = (app[:app.index("async function updateCatalog")].replace("seed=152", "seed=allSeeds[0]")
       .replace("recordings = recorded", "recordings = original").replace('(replay?"재촬영 ":"원 평가 ")+', '')
       .replace("재현 영상", "평가 영상"))
trace = (dist / "100k/trace.js").read_text().replace("seed=152", "seed=allSeeds[0]").replace('" / 30"', '" / "+allSeeds.length').replace('원 평가 ', '')
if expert_only:
    app = app.replace("players=[];seed=value;", 'players=[];seed=value;$("#compare-model").href="../fullft-100k-new30/?seed="+seed;')
    trace = trace.replace("pause();seed=s;", 'pause();seed=s;$("#compare-model").href="../fullft-100k-new30/?seed="+seed;')
publish("app.js", app)
publish("trace.js", trace)
previous = 0
while previous != 60:
    ready = []
    for seed in range(156, 186):
        logs = [evaluation/"episodes"/f"{seed}-{task}.json" for task in ("slot","stack")]
        if all(p.exists() for p in logs):
            rows = [json.loads(p.read_text()) for p in logs]
            assert rows[0]["spawn"] == rows[1]["spawn"]
            ready.extend([{k:r[k] for k in ("seed","task","success","steps","lifted","placed_order","final_at_goal")} for r in rows])
    if len(ready) != previous:
        payload = json.dumps(ready, separators=(",",":"))
        publish("catalog.json", payload)
        publish("original.js", "const original="+payload+";\n")
        previous = len(ready)
    if previous != 60:
        time.sleep(4)
