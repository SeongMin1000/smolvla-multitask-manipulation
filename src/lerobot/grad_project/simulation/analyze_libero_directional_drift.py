"""Measure signed descent drift in recorded closed-loop prompt pairs, without GPU.

Positive task-relative error points from the requested goal toward the other
goal. Also measure absolute bowl and target motion along the common plate->back
axis to distinguish error growth from target displacement and common motion.
"""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("var/libero90_pair/public_reference/alexsuw_seen100k/prompt_pairs_20261117")
OUT = ROOT / "directional_drift"
MOVING = "akita_black_bowl_2"
GOALS = {"A": "plate_1", "B": "akita_black_bowl_3"}


def describe(values):
    a = np.asarray(values, dtype=float)
    return {"n": len(a), "mean": float(a.mean()), "median": float(np.median(a)),
            "min": float(a.min()), "max": float(a.max())} if len(a) else {"n": 0}


def analyze(data):
    trace, record = data["trajectory"], data["record"]
    task = record["prompt"]
    positions = {k: np.array([r["positions"][k] for r in trace]) for k in (MOVING, *GOALS.values())}
    bowl, goal = positions[MOVING], positions[GOALS[task]]
    initial = data["initial"]["positions"]
    axis = (np.asarray(initial[GOALS["B"]]) - np.asarray(initial[GOALS["A"]]))[:2]
    axis /= np.linalg.norm(axis)
    sign = 1 if task == "A" else -1
    error = (bowl[:, :2] - goal[:, :2]) @ axis * sign * 1000
    perpendicular = np.array([-axis[1], axis[0]])
    side_error = (bowl[:, :2] - goal[:, :2]) @ perpendicular * 1000
    lift = np.array([r["lift_mm"] for r in trace])
    command = np.array([r["env_action"][-1] for r in trace])
    lifted = next((i + 9 for i in range(len(trace)-9) if (lift[i:i+10] >= 20).all()), None)
    result = {"init": record["init"], "task": task, "correct_ever": record["correct_ever"],
              "correct_final": record["correct_final"], "included": False}
    if lifted is None:
        result["exclusion_reason"] = "No 20mm lift sustained for 10 frames; no transport descent"
        return result, None
    openings = [i for i in range(max(1, lifted), len(trace)) if command[i-1] > 0 and command[i] < 0]
    stable = next((i for i in openings if i+5 <= len(trace) and (command[i:i+5] < 0).all()), None)
    if stable is None:
        result["exclusion_reason"] = "No post-lift opening command sustained for 5 frames"
        return result, None
    first_open = openings[0]
    peak = lifted + int(np.argmax(lift[lifted:stable+1]))
    result.update(included=True, lift_step=lifted, peak_step=peak,
                  first_open_step=first_open, sustained_open_step=stable,
                  sustained_open_s=(stable+1)/20,
                  opening_error_mm=float(error[stable]),
                  first_open_error_mm=float(error[first_open]),
                  opening_perpendicular_error_mm=float(side_error[stable]),
                  opening_distance_xy_mm=float(np.linalg.norm(bowl[stable,:2]-goal[stable,:2])*1000),
                  post_open_0p5s_error_mm=float(error[min(stable+10,len(trace)-1)]),
                  final_error_mm=float(error[-1]),
                  first_open_delta_0p5s_mm=float(error[first_open]-error[max(0,first_open-10)]),
                  first_open_delta_1s_mm=float(error[first_open]-error[max(0,first_open-20)]),
                  first_open_z_change_0p5s_mm=float(lift[first_open]-lift[max(0,first_open-10)]),
                  height_windows={})
    for height in (10, 20, 30, 40, 60):
        threshold = lift[stable] + height
        crossing = next((i for i in range(peak+1, stable+1) if lift[i] <= threshold < lift[i-1]), None)
        if crossing is None:
            result["height_windows"][str(height)] = None
            continue
        i = crossing
        w = float((lift[i-1]-threshold)/(lift[i-1]-lift[i]))
        interp = lambda a: a[i-1] + w*(a[i]-a[i-1])
        start_error = float(interp(error))
        bowl_motion = float((bowl[stable,:2]-interp(bowl[:,:2])) @ axis * 1000)
        goal_motion = float((goal[stable,:2]-interp(goal[:,:2])) @ axis * 1000)
        delta = float(error[stable]-start_error)
        np.testing.assert_allclose(delta, sign*(bowl_motion-goal_motion), atol=1e-9)
        result["height_windows"][str(height)] = {
            "start_fractional_step": i-1+w, "start_s": (i+w)/20,
            "start_error_mm": start_error, "end_error_mm": float(error[stable]),
            "delta_error_mm": delta,
            "bowl_motion_plate_to_back_mm": bowl_motion,
            "target_motion_plate_to_back_mm": goal_motion,
            "start_goal_distance_xy_mm": float(np.linalg.norm(interp(bowl[:,:2])-interp(goal[:,:2]))*1000),
        }
    return result, {"error": error, "lift": lift, "side_error": side_error}


def main():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    OUT.mkdir(exist_ok=True)
    rows, signals = [], {}
    for file in sorted(ROOT.glob("init??_?.json")):
        result, signal = analyze(json.loads(file.read_text()))
        rows.append(result)
        signals[(result["init"], result["task"])] = signal
    assert len(rows) == 20
    aggregates = {}
    for task in ("A", "B"):
        included = [r for r in rows if r["task"] == task and r["included"]]
        windows = [r["height_windows"]["30"] for r in included if r["height_windows"]["30"]]
        aggregates[task] = {
            "total": 10, "included": len(included),
            "opening_error_mm": describe([r["opening_error_mm"] for r in included]),
            "descent30_delta_error_mm": describe([w["delta_error_mm"] for w in windows]),
            "descent30_bowl_motion_plate_to_back_mm": describe([w["bowl_motion_plate_to_back_mm"] for w in windows]),
            "opening_error_gt10mm_count": sum(r["opening_error_mm"] > 10 for r in included),
            "opening_error_gt20mm_count": sum(r["opening_error_mm"] > 20 for r in included),
            "positive_drift_and_gt10mm_end_count": sum(
                r["opening_error_mm"] > 10 and r["height_windows"]["30"] is not None
                and r["height_windows"]["30"]["delta_error_mm"] > 5 for r in included),
            "sensitivity": {},
        }
        for height in (10,20,30,40,60):
            subset = [r["height_windows"][str(height)] for r in included if r["height_windows"][str(height)]]
            aggregates[task]["sensitivity"][str(height)] = {
                "n": len(subset), "positive_delta": sum(w["delta_error_mm"]>0 for w in subset),
                "delta_mm": describe([w["delta_error_mm"] for w in subset])}
    summary = {"source": str(ROOT), "definitions": {
        "signed_error": "XY bowl-minus-requested-goal dot initial requested-to-other goal unit axis, mm",
        "opening": "first close-to-open command after sustained lift that stays open for >=5 steps (0.25s); not measured contact release",
        "descent30": "first downward crossing of opening-height+30mm after pre-opening lift peak, to sustained-open onset; linear interpolation",
        "scope": "first placement attempt; success and failure included; A7/8 excluded due no sustained lift",
        "limitations": "body origins not rim/mesh centers; target motion subtracted; passage toward other goal can be corrective if error stays negative; no causal training attribution",
    }, "aggregates": aggregates, "episodes": rows}
    (OUT / "summary.json").write_text(json.dumps(summary, indent=2))
    fields = ["init","task","included","correct_ever","opening_error_mm","first_open_error_mm",
              "opening_perpendicular_error_mm","final_error_mm","descent30_start_mm","descent30_delta_mm",
              "bowl_world_motion_mm","target_world_motion_mm"]
    with (OUT / "metrics.csv").open("w") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for r in rows:
            flat = {k: r.get(k) for k in fields}
            w = r.get("height_windows",{}).get("30")
            if w:
                flat.update(descent30_start_mm=w["start_error_mm"],descent30_delta_mm=w["delta_error_mm"],
                            bowl_world_motion_mm=w["bowl_motion_plate_to_back_mm"],target_world_motion_mm=w["target_motion_plate_to_back_mm"])
            writer.writerow(flat)
    fig, axs = plt.subplots(10, 2, figsize=(13, 28), constrained_layout=True)
    for r in rows:
        ax = axs[r["init"], 0 if r["task"] == "A" else 1]
        ax.set_title(f'init{r["init"]:02d} {r["task"]} | official ever success: {r["correct_ever"]}')
        if not r["included"]:
            ax.text(.1,.5,"No sustained lift: excluded",transform=ax.transAxes)
            continue
        s = signals[(r["init"],r["task"])]
        time = (np.arange(len(s["error"]))+1)/20
        lo, hi = max(0,r["peak_step"]-5), min(len(time),r["sustained_open_step"]+21)
        ax.plot(time[lo:hi],s["error"][lo:hi],color="#1769aa",label="signed XY error")
        ax.axhline(0,color="black",lw=.8)
        ax.axhline(10,color="red",lw=.7,ls=":")
        twin = ax.twinx()
        twin.plot(time[lo:hi],s["lift"][lo:hi],color="#888888",alpha=.5,label="lift height")
        twin.set_ylabel("lift (mm)",color="#777777")
        ax.axvline((r["first_open_step"]+1)/20,color="#e59332",ls=":",label="first open command")
        ax.axvline(r["sustained_open_s"],color="#b52e46",ls="--",label="sustained open")
        w=r["height_windows"]["30"]
        if w:
            ax.axvspan(w["start_s"],r["sustained_open_s"],color="#55aa88",alpha=.15)
            ax.scatter([w["start_s"],r["sustained_open_s"]],[w["start_error_mm"],r["opening_error_mm"]],color="#1769aa",s=15)
        ax.set_xlabel("time (s)")
        ax.set_ylabel("error toward OTHER goal (mm)")
        ax.grid(alpha=.15)
        if r["init"]==0:
            ax.legend(fontsize=6)
    fig.savefig(OUT / "all_descent_curves.png",dpi=130)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(10,5),constrained_layout=True)
    for task,color,offset in (("A","#2376ba",-.12),("B","#dc7541",.12)):
        rr=[r for r in rows if r["task"]==task and r["included"]]
        ax.bar([r["init"]+offset for r in rr],[r["height_windows"]["30"]["delta_error_mm"] for r in rr],width=.24,color=color,label=task)
    ax.axhline(0,color="black",lw=.8)
    ax.set_xticks(range(10))
    ax.set_xlabel("Initial layout ID (A7/A8: no transport)")
    ax.set_ylabel("Signed error change over last 30mm descent (mm)")
    ax.set_title("Positive: toward the other task's goal; negative: opposite")
    ax.legend()
    fig.savefig(OUT / "descent_change.png",dpi=150)
    plt.close(fig)
    html='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>하강 방향 편향 분석</title>
<style>body{max-width:1200px;margin:30px auto;padding:0 18px;background:#111c27;color:#e4edf5;font:17px/1.6 sans-serif}a{color:#89ceff}table{border-collapse:collapse;width:100%}td,th{border:1px solid #526575;padding:8px}img{max-width:100%}</style>
<h1>목표에 내려놓을 때 다른 작업의 목표 쪽으로 치우치는가?</h1>
<p>같은 초기 배치의 공개 모델 A/B 실행 20회에서 저장한 실제 물체 XYZ를 사용했다. 새 모델 추론·학습 없이 전체 성공/실패를 분석했다.</p>
<p><b>A는 분석 가능한 8회 모두 마지막 30mm 하강 구간에서 뒤쪽 그릇 방향으로 움직였다.
그중 init2·4는 다른 목표 쪽 오차가 커지면서 1cm 이상 남았다.
B는 10회 모두 접시 반대 방향으로 움직였다. 따라서 서로 상대 목표로 끌리는 대칭적인 혼동 패턴은 아니다.</b></p>
<p>A에서 그 방향으로 움직인 모든 경우를 나쁜 편향으로 세면 안 된다. 음수 오차가 0으로 가까워지는 경우는 정답 방향 보정이다.
B도 접시 쪽에 오차가 남은 경우가 있지만, 하강 중에는 그 오차를 줄였다.
두 작업에서 공통으로 ‘접시→뒤쪽 그릇’ 방향 성분이 나타났으며, 자연스러운 배치 궤적·파지 자세·접촉·제어 중 무엇 때문인지는 이 분석만으로 확정할 수 없다.</p>
<h2>측정 기준</h2><p>+는 현재 지시의 목표에서 다른 작업 목표로 향하는 방향, −는 그 반대다.
그릇과 목표의 몸체 원점 사이 수평 오차를 그 방향으로 투영했다. 실제 물체 이동과 목표 자체의 이동도 분리했다.</p>
<p>지속 열기 시작=파지 후 0.25초 이상 이어지는 첫 열기 명령의 시작. 실제 접촉 해제 시점은 아니다.
그때 그릇 높이보다 30mm 높은 지점을 하강하며 통과한 순간부터 지속 열기 시작까지 비교했다.
10/20/40/60mm 기준과 최초 열기 전 0.5/1초 기준도 JSON에 저장했다. A7·8은 집어 운반하지 못해 하강 비교에서 제외했다.</p>
<p>마지막 1초 전체에는 목표로 이동하는 운송 과정이 섞여 A의 방향 변화 부호가 달라진다. 따라서 이 결과는 전체 운송이 아니라 배치 끝부분의 국소 움직임을 뜻한다.</p>
<h2>실행별 수치 (mm)</h2><table><tr><th>배치</th><th>작업</th><th>공식 성공 경험</th><th>하강 시작 방향 오차</th><th>열기 방향 오차</th><th>변화</th><th>실제 그릇 이동: 접시→뒤쪽</th></tr>'''
    for r in rows:
        html+=f'<tr><td>{r["init"]}</td><td>{r["task"]}</td><td>{r["correct_ever"]}</td>'
        if not r["included"]:
            html+='<td colspan="4">집어 운반하지 못해 제외</td></tr>'
            continue
        w=r["height_windows"]["30"]
        html+=''.join(f'<td>{v:+.1f}</td>' for v in (w["start_error_mm"],r["opening_error_mm"],w["delta_error_mm"],w["bowl_motion_plate_to_back_mm"]))+'</tr>'
    html+='''</table><h2>하강 중 방향 오차 변화</h2><img src="descent_change.png">
<h2>전체 시간 곡선</h2><p>파랑=방향 오차, 회색=초기 대비 높이, 초록 음영=마지막 30mm 하강 구간, 주황 점선=첫 열기 명령, 빨강 점선=지속 열기 명령 시작.</p><img src="all_descent_curves.png">
<p><a href="../">원본 A/B 영상</a> · <a href="metrics.csv">수치 CSV</a> · <a href="summary.json">구간·민감도 포함 JSON</a></p></html>'''
    (OUT / "index.html").write_text(html)
    print(json.dumps(aggregates,indent=2))


if __name__ == "__main__":
    main()
