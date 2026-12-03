"""Paired single/joint descent metrics with identical analysis to public model."""

import csv
import json

import numpy as np

from lerobot.grad_project.simulation.analyze_libero_directional_drift import analyze, describe
from lerobot.grad_project.simulation.evaluate_libero_local_drift import OUT


def main():
    import imageio.v2 as imageio
    import matplotlib
    from PIL import Image, ImageDraw

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    records = json.loads((OUT / "episodes.json").read_text())
    result_dir = OUT / "analysis"
    result_dir.mkdir(exist_ok=True)
    rows, signals = [], {}
    for record in records:
        stem = record["video"].replace(".mp4", "")
        data = json.loads((OUT / f"{stem}.json").read_text())
        row, signal = analyze(data)
        row.update(model=record["model"], video=record["video"], other_ever=record["other_ever"],
                   initial_fingerprint=record["initial_fingerprint"],
                   original_prefix_max_action_difference=record["original_prefix_max_action_difference"])
        row["valid_30mm"] = bool(row["included"] and row["height_windows"]["30"] is not None)
        rows.append(row)
        signals[(record["model"], row["task"], row["init"])] = signal
    pairs, summaries = [], {}
    for task in ("A", "B"):
        for init in range(10):
            pair = {r["model"]: r for r in rows if r["task"] == task and r["init"] == init}
            if f"single_{task}" not in pair or "joint" not in pair:
                continue
            single, joint = pair[f"single_{task}"], pair["joint"]
            assert single["initial_fingerprint"] == joint["initial_fingerprint"]
            item = {"task": task, "init": init, "same_initial_input_and_state": True,
                    "eligible": single["valid_30mm"] and joint["valid_30mm"],
                    "single": single, "joint": joint}
            if item["eligible"]:
                for metric, getter in (
                    ("opening_error", lambda r: r["opening_error_mm"]),
                    ("opening_positive_error", lambda r: max(0, r["opening_error_mm"])),
                    ("descent30_change", lambda r: r["height_windows"]["30"]["delta_error_mm"]),
                ):
                    a, b = getter(single), getter(joint)
                    item[metric] = {"single_mm": a, "joint_mm": b, "joint_minus_single_mm": b-a}
            pairs.append(item)
        eligible = [p for p in pairs if p["task"] == task and p["eligible"]]
        summaries[task] = {"completed_pairs": sum(p["task"] == task for p in pairs),
                           "eligible_pairs": len(eligible), "eligible_ids": [p["init"] for p in eligible],
                           "paired_metrics": {}, "all_runs": {}}
        for metric in ("opening_error", "opening_positive_error", "descent30_change"):
            summaries[task]["paired_metrics"][metric] = {
                k: describe([p[metric][k] for p in eligible])
                for k in ("single_mm", "joint_mm", "joint_minus_single_mm")}
        for model in (f"single_{task}", "joint"):
            subset = [r for r in rows if r["task"] == task and r["model"] == model]
            valid = [r for r in subset if r["valid_30mm"]]
            summaries[task]["all_runs"][model] = {
                "n": len(subset), "correct_ever": sum(r["correct_ever"] for r in subset),
                "correct_final": sum(r["correct_final"] for r in subset),
                "other_ever": sum(r["other_ever"] for r in subset),
                "valid_30mm_n": len(valid),
                "opening_gt10mm": sum(r["opening_error_mm"] > 10 for r in valid),
                "opening_gt20mm": sum(r["opening_error_mm"] > 20 for r in valid),
                "drift_gt5mm_and_end_gt10mm": sum(r["opening_error_mm"]>10 and r["height_windows"]["30"]["delta_error_mm"]>5 for r in valid),
                "all_valid_opening_error_mm": describe([r["opening_error_mm"] for r in valid]),
                "all_valid_drift_mm": describe([r["height_windows"]["30"]["delta_error_mm"] for r in valid]),
                "sensitivity": {str(h): {
                    "n": sum(r["height_windows"][str(h)] is not None for r in valid),
                    "positive_change": sum(r["height_windows"][str(h)] is not None and r["height_windows"][str(h)]["delta_error_mm"]>0 for r in valid),
                    "delta_gt5mm_and_end_gt10mm": sum(r["height_windows"][str(h)] is not None and r["height_windows"][str(h)]["delta_error_mm"]>5 and r["opening_error_mm"]>10 for r in valid)
                } for h in (10,20,30,40,60)},
            }
    summary = {"completed_episodes": len(records), "planned_episodes": 40, "tasks": summaries,
               "pairs": pairs, "episodes": rows,
               "limits": ["one training seed; ten layouts/task", "conditional descent subset differs from all-run success rate",
                          "opening command proxy, not measured contact release", "matched task exposure but different update counts and task batch sizes",
                          "association with training setup, not proof of gradient conflict", "native A/B initial states; compare single and joint within each task"]}
    (result_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    with (result_dir / "metrics.csv").open("w") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model","task","init","correct_ever","valid_30mm","start_error_mm","opening_error_mm","delta_mm","bowl_plate_to_back_mm","target_plate_to_back_mm"])
        for r in rows:
            w = r.get("height_windows",{}).get("30")
            writer.writerow([r["model"],r["task"],r["init"],r["correct_ever"],r["valid_30mm"],
                             w["start_error_mm"] if w else None,r.get("opening_error_mm"),
                             w["delta_error_mm"] if w else None,w["bowl_motion_plate_to_back_mm"] if w else None,
                             w["target_motion_plate_to_back_mm"] if w else None])
    fig, axs = plt.subplots(10,2,figsize=(13,28),constrained_layout=True)
    for task in ("A","B"):
        for init in range(10):
            ax = axs[init,0 if task=="A" else 1]
            ax.set_title(f"{task} init{init:02d}")
            for model,color,label in ((f"single_{task}","#2677b8","single"),("joint","#dc7541","joint")):
                r = next((r for r in rows if (r["model"],r["task"],r["init"])==(model,task,init)),None)
                if r is None:
                    continue
                if not r["included"]:
                    ax.plot([],[],c=color,label=f"{label}: no lift/open window")
                    continue
                signal = signals[(model,task,init)]
                times = (np.arange(len(signal["error"]))-r["sustained_open_step"])/20
                mask = (times >= -1.5) & (times <= .5)
                ax.plot(times[mask],signal["error"][mask],c=color,label=label)
                w=r["height_windows"]["30"]
                if w:
                    ax.scatter([w["start_s"]-r["sustained_open_s"],0],[w["start_error_mm"],r["opening_error_mm"]],c=color,s=20)
            ax.axhline(0,c="black",lw=.6)
            ax.axhline(10,c="red",lw=.6,ls=":")
            ax.axvline(0,c="gray",lw=.6,ls="--")
            ax.set_xlabel("seconds relative to sustained opening command")
            ax.set_ylabel("error toward OTHER goal (mm)")
            ax.grid(alpha=.2)
            handles,_=ax.get_legend_handles_labels()
            if handles: ax.legend(fontsize=7)
    fig.savefig(result_dir/"paired_curves.png",dpi=120)
    plt.close(fig)
    fig, axes = plt.subplots(1,2,figsize=(12,5),constrained_layout=True)
    for ax,task in zip(axes,("A","B"),strict=True):
        for p in pairs:
            if p["task"]!=task or not p["eligible"]:
                continue
            a,b=p["single"],p["joint"]
            start=(a["opening_error_mm"],a["opening_perpendicular_error_mm"])
            end=(b["opening_error_mm"],b["opening_perpendicular_error_mm"])
            ax.scatter(*start,c="#2677b8",s=25)
            ax.scatter(*end,c="#dc7541",s=25)
            ax.annotate(str(p["init"]),end,xytext=(3,3),textcoords="offset points",fontsize=8)
            ax.annotate("",xy=end,xytext=start,arrowprops={"arrowstyle":"->","color":"gray","alpha":.5})
        ax.axvline(0,c="black",lw=.8)
        ax.axhline(0,c="black",lw=.8)
        ax.axvline(10,c="red",ls=":",lw=.8)
        ax.scatter([],[],c="#2677b8",label="single")
        ax.scatter([],[],c="#dc7541",label="joint")
        ax.set_title(f"{task}: opening position relative to requested goal")
        ax.set_xlabel("toward OTHER goal (+mm)")
        ax.set_ylabel("perpendicular signed error (mm)")
        ax.set_aspect("equal",adjustable="datalim")
        ax.grid(alpha=.2)
        ax.legend()
    fig.savefig(result_dir/"paired_opening_positions.png",dpi=150)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.5),constrained_layout=True)
    for ax,init in zip(axes,(2,5),strict=True):
        for model,color,label in (("single_B","#2677b8","single"),("joint","#dc7541","joint")):
            r=next((r for r in rows if r["model"]==model and r["task"]=="B" and r["init"]==init),None)
            if r is None or not r["valid_30mm"]:continue
            signal=signals[(model,"B",init)]
            times=(np.arange(len(signal["error"]))-r["sustained_open_step"])/20
            mask=(times>=-1.5)&(times<=.5)
            ax.plot(times[mask],signal["error"][mask],color=color,label=label)
            for height,marker in ((30,"o"),(10,"^")):
                w=r["height_windows"][str(height)]
                if w:ax.scatter(w["start_s"]-r["sustained_open_s"],w["start_error_mm"],color=color,marker=marker,s=45)
            ax.scatter(0,r["opening_error_mm"],color=color,marker="s",s=40)
        ax.axhline(0,c="black",lw=.7)
        ax.axhline(10,c="red",ls=":",lw=.7)
        ax.axvline(0,c="gray",ls="--",lw=.7)
        ax.set_title(f"B layout {init}: plateward error")
        ax.set_xlabel("seconds relative to sustained opening")
        ax.set_ylabel("plateward (+mm)")
        ax.grid(alpha=.2)
        handles,_=ax.get_legend_handles_labels()
        if handles:ax.legend()
    fig.savefig(result_dir/"B_examples.png",dpi=150)
    plt.close(fig)
    html='''<!doctype html><html lang="ko"><meta charset="utf-8"><title>우리 모델 단독·공동 하강 편향 비교</title>
<style>body{max-width:1200px;margin:30px auto;padding:0 16px;background:#101b26;color:#e8eef4;font:17px/1.6 sans-serif}a{color:#91cfff}table{border-collapse:collapse;width:100%}td,th{border:1px solid #516577;padding:8px}.pair{display:grid;grid-template-columns:1fr 1fr;gap:15px}video,img{width:100%}section{margin:30px 0;padding:16px;background:#1b2c3a}@media(max-width:700px){.pair{grid-template-columns:1fr}}</style>
<h1>우리 모델: 단독·공동 학습 후 하강 편향</h1>'''
    html+=f'<p>완료 {len(records)}/40회. 단독 A/B 10k · 공동20k. 작업별 데이터 노출량 동일. 모델을 새로 학습하지 않고 각 작업의 동일 초기 상태·시드에서20초씩 다시 실행했다.</p>'
    html+='''<p>기존 실행은 최초 성공 판정에서 종료돼 열기 구간이 누락됐다. 이번 실행은 성공 후에도 계속 기록했다.
단독·공동의 초기 이미지·로봇·물리 상태 해시가 일치하는지 검사했다. A와 B 사이의 초기 배치 동일성을 요구한 실험은 아니다.</p>
<p>+는 다른 작업의 목표 쪽 오차, −는 반대쪽. 공개 모델과 동일하게 지속 열기(0.25초 이상) 시작 전 마지막30mm하강을 비교한다.
이는 실제 접촉 해제 시점의 측정이 아니다. 음수에서0으로 이동하는 것은 정답 방향 보정일 수 있다.</p>
<h2>양쪽 모두 분석 가능한 같은 배치만 비교</h2><table><tr><th>작업</th><th>비교 배치 수</th><th>열기 방향 오차: 단독→공동</th><th>양수 오차만: 단독→공동</th><th>하강 변화: 단독→공동</th></tr>'''
    for task,s in summaries.items():
        html+=f'<tr><td>{task}</td><td>{s["eligible_pairs"]}</td>'
        for metric in ("opening_error","opening_positive_error","descent30_change"):
            m=s['paired_metrics'][metric]
            html+=f'<td>{m["single_mm"].get("mean",float("nan")):+.1f} → {m["joint_mm"].get("mean",float("nan")):+.1f} mm</td>'
        html+='</tr>'
    html+='</table><p>양수 오차만=각 실행에서 max(방향 오차,0)을 취한 뒤 평균. 반대쪽 오차와 상쇄되지 않게 함께 표시했다.</p><h2>전체 실행 기록</h2><table><tr><th>모델/작업</th><th>성공 판정 경험</th><th>마지막 성공 판정</th><th>하강 분석 가능</th><th>열기 오차 &gt;10mm</th><th>하강 +5mm 초과·끝 +10mm 초과</th></tr>'
    for task,s in summaries.items():
        for model,a in s['all_runs'].items():
            html+=f'<tr><td>{model}/{task}</td><td>{a["correct_ever"]}/{a["n"]}</td><td>{a["correct_final"]}/{a["n"]}</td><td>{a["valid_30mm_n"]}/{a["n"]}</td><td>{a["opening_gt10mm"]}/{a["valid_30mm_n"]}</td><td>{a["drift_gt5mm_and_end_gt10mm"]}/{a["valid_30mm_n"]}</td></tr>'
    html+='</table><p>파지 실패·미열기 실행은 전체 성공률에는 포함하고 하강 평균에서는 제외한다. 한 학습 시드·작업당10배치이며, 학습 업데이트 수·작업별 배치 크기가 다르므로 그래디언트 충돌의 인과 증명은 아니다.</p><h2>열기 시점 위치의 변화</h2><p>원점=요청 목표. 오른쪽=다른 목표 방향. 화살표=동일 배치에서 단독→공동. 두 모델 모두 하강 분석이 가능한 배치만 표시.</p><img src="paired_opening_positions.png"><h2>같은 배치별 영상과 수치</h2>'
    if len(records)==40:
        html+='''<p><b>확인된 국소 치우침:</b> B 배치2는 단독과 공동 모두 마지막30mm하강에서 접시 쪽 오차가 약11mm 증가했다.
배치5는 열기 시점 단독−17.2mm, 공동+26.4mm로 방향이 바뀌었다.
이 배치 공동 모델은30mm구간 전체에서는 오차를 줄였지만, 마지막10mm에서는+17.2→+26.4mm로 다시 늘었다.
실제 이동 그릇의 접시 방향 이동6.5mm와 목표 그릇의 반대 방향 이동2.8mm가 합쳐진 상대 오차다.
이는 특정 배치에서 공동 모델이 더 치우친 관찰이며 전체적 악화나 간섭의 원인 증명은 아니다.</p>
<p>B의 접시 쪽1cm초과 잔여 오차는 단독4/10,공동3/10. 공동에서 개선·악화가 섞였다.
A는 하강 분석 가능 단독8회·공동9회에서 다른 목표 쪽1cm초과 잔여 오차가 없었다.</p>
<img src="B_examples.png"><p>원=30mm하강 시작, 삼각형=10mm하강 시작, 사각형=지속 열기 시작.
위 표의 하강 악화 횟수는 사전에 사용한30mm기준이다.10mm구간의 국소 반전은 별도로 보며, 유리한 구간으로 전체 결론을 바꾸지 않는다.</p>'''
    for p in pairs:
        sheet_path=result_dir/f'{p["task"]}_init{p["init"]:02d}_phases.jpg'
        if not sheet_path.exists():
            sheet=Image.new("RGB",(512,4*150),(20,27,35))
            draw=ImageDraw.Draw(sheet)
            for column,label in enumerate(("single","joint")):
                r=p[label]
                indices=(0,79,119,399)
                if r["valid_30mm"]:
                    indices=(round(r["height_windows"]["30"]["start_fractional_step"]),
                             r["sustained_open_step"],min(399,r["sustained_open_step"]+20),399)
                with imageio.get_reader(OUT/r["video"]) as reader:
                    for row,step in enumerate(indices):
                        x,y=column*256,row*150
                        draw.text((x+3,y+3),f'{label} t={(step+1)/20:.2f}s',fill="white")
                        sheet.paste(Image.fromarray(reader.get_data(step)),(x,y+22))
            sheet.save(sheet_path)
        html+=f'<section id="{p["task"]}{p["init"]}"><h2>{p["task"]} 배치 {p["init"]}</h2><button onclick="this.parentElement.querySelectorAll(\'video\').forEach(v=>{{v.currentTime=0;v.play()}})">두 영상 처음부터 재생</button><div class="pair">'
        for label in ("single","joint"):
            r=p[label]
            message=r.get("exclusion_reason","30mm 하강 구간 없음")
            if r["valid_30mm"]:
                w=r["height_windows"]["30"]
                message=f'방향 오차 {w["start_error_mm"]:+.1f} → {r["opening_error_mm"]:+.1f}mm / 변화 {w["delta_error_mm"]:+.1f}mm'
            html+=f'<div><h3>{label}</h3><p>{message}</p><video controls preload="metadata" src="../{r["video"]}"></video></div>'
        html+=f'</div><details><summary>하강·열기 장면 비교</summary><p>분석 가능한 실행은 30mm하강 시작·지속 열기·1초 후·마지막 장면. 제외된 실행은 고정 시점. 각 영상의 시각은 셀에 표시.</p><img src="{sheet_path.name}" style="max-width:768px"></details></section>'
    html+='<h2>전체 배치 하강 곡선</h2><p>파랑=단독, 주황=공동. 점=마지막30mm하강 시작·지속 열기 시작.</p><img src="paired_curves.png"><p><a href="metrics.csv">수치 CSV</a> · <a href="summary.json">상세 JSON</a></p></html>'
    (result_dir/"index.html").write_text(html)
    print(json.dumps(summaries,indent=2))


if __name__ == "__main__":
    main()
