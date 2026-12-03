"""Summarize paired one-step interventions without claiming physical causation."""

import argparse
import json
from pathlib import Path

import pandas as pd


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    out = a.output
    status = json.loads((out / "status.json").read_text())
    assert status["complete"]
    settings = json.loads((out / "manifest.json").read_text())["args"]
    df = pd.read_csv(out / "evaluation.csv")
    updates = pd.read_csv(out / "updates.csv")
    keys = ["color", "repeat", "objective", "lr"]
    records = []
    for key, group in df.groupby(keys):
        row = dict(zip(keys, key, strict=True))
        t1, t2 = group[group.task == "Task1"], group[group.task == "Task2"]
        u = updates
        for k, value in row.items():
            u = u[u[k] == value]
        assert len(u) == 1
        u = u.iloc[0]
        before_train = (5 * u.train_arm_before + u.train_grip_before) / 6
        after_train = (5 * u.train_arm_after + u.train_grip_after) / 6
        row.update(t2_train_full_change_pct=100 * (after_train / before_train - 1),
            t2_eval_full_change_pct=100 * t2.delta_fm_full.mean() / t2.before_fm_full.mean(),
            t1_eval_full_change_pct=100 * t1.delta_fm_full.mean() / t1.before_fm_full.mean(),
            t1_center_before_mm=t1.before_signed_center_mm.mean(), t1_center_after_mm=t1.signed_center_mm.mean(),
            t1_center_delta_mm=t1.delta_signed_center_mm.mean(),
            t1_planar_rmse_delta_mm=t1.delta_planar_rmse_mm.mean(),
            t1_more_inward_fraction=(t1.delta_signed_center_mm > 0).mean(),
            # Increased signed error can correct a negative error; track increased inward part separately.
            t1_positive_inward_error_delta_mm=(t1.signed_center_mm.clip(lower=0) - t1.before_signed_center_mm.clip(lower=0)).mean(),
            update_norm=u.update_norm, gradient_norm=u.gradient_norm)
        row["joint_adverse_signature"] = bool(row["t2_train_full_change_pct"] < 0 and row["t2_eval_full_change_pct"] < 0
            and row["t1_center_delta_mm"] > 0 and row["t1_positive_inward_error_delta_mm"] > 0
            and row["t1_planar_rmse_delta_mm"] > 0)
        records.append(row)
    paired = pd.DataFrame(records)
    paired.to_csv(out / "paired_conditions.csv", index=False)
    agg = paired.groupby(["color", "objective", "lr"], as_index=False).mean(numeric_only=True)
    agg.to_csv(out / "paired_summary.csv", index=False)
    colors = ["Red", "Yellow", "Wood", "Green", "Blue"]
    colors = [c for c in colors if c in set(paired.color)]
    primary_lr = paired.lr.max()
    primary = agg[(agg.objective == "full") & (agg.lr == primary_lr)].set_index("color").loc[colors]
    table = ["| 색상 | T2 평가 FM 손실 변화 | T1 중앙 방향 오차 변화 | T1 평면 RMSE 변화 | 동시 악화 조건 수 |",
             "|---|---:|---:|---:|---:|"]
    for c, r in primary.iterrows():
        subset = paired[(paired.color == c) & (paired.objective == "full") & (paired.lr == primary_lr)]
        table.append(f"| {c} | {r.t2_eval_full_change_pct:+.2f}% | {r.t1_center_delta_mm:+.3f} mm | {r.t1_planar_rmse_delta_mm:+.3f} mm | {int(subset.joint_adverse_signature.sum())}/{len(subset)} |")
    component_table = ["| 색상 | 전체6축 손실 | 팔5축 손실 | 그리퍼 손실 |",
                       "|---|---:|---:|---:|"]
    for c in colors:
        values = agg[(agg.color == c) & (agg.lr == primary_lr)].set_index("objective")
        component_table.append("| " + c + " | " + " | ".join(
            f"{values.loc[obj, 't1_center_delta_mm']:+.3f} mm" for obj in ["full", "arm", "gripper"]) + " |")
    consistent = []
    for c in colors:
        subset = paired[(paired.color == c) & (paired.objective == "full")]
        if subset.joint_adverse_signature.all():
            consistent.append(c)
    report = f"""# 원본575 Task2 단일 업데이트의 Task1 전이 검사

원본 `575ep / checkpoint285000`을 사용했다. 모든 조건은 같은 원본 가중치에서 독립적으로 시작했다. 원본 파일 해시 보존, 가중치 정확한 복원, 업데이트 없는 동일 입력 재평가를 확인했다.

## 설정

- 각 색상별 서로 겹치지 않는 Task2 업데이트 배치{settings['repeats']}개, 배치당{settings['update_batch']}개 에피소드.
- 평가: Task1/Task2 각각{settings['eval_episodes']}개 에피소드. 검사한 {len(colors)}개 색상에서 같은 평가 에피소드를 사용했다. 이 에피소드들은 이번 업데이트에서 제외했지만 원본575 학습에는 포함됐으므로 새로운 상태 일반화 검사가 아니다.
- 전체6축 / 팔5축 / 그리퍼1축 FM 손실로 나누어 각각 fresh AdamW 한 스텝. LR `2e-8`, `2e-7`, betas(.9,.95), eps1e-8, weight decay1e-10, clipping10. FP32, 전체 원본 학습 범위, augmentation 없음.
- 기존 시연의 파지 후 구간에서 기록된 그리퍼 열림을 검출하고, 그 이전47프레임을 기준으로50개 행동을 예측했다. 시작점은 파지 후 annotation 범위로 제한했다. 위치 평가는 기록된 열림까지의 마지막15프레임에 한정했다. 실제 접촉이나 놓기 완료 검출은 아니다.
- Task1 예측은 관측/지시문/초기 노이즈{settings['draws']}개를 업데이트 전후 동일하게 유지했다. FK로 계산한 그리퍼 기준점과 같은 시각의 시연 기준점 간 오차를 평가했다.
- 중앙 방향의 양수는 Task2 적층 기준점 방향이다. 양수 변화만으로 악화라고 하지 않고, 양의 안쪽 오차 및 전체 평면 RMSE 증가도 함께 확인했다.

## 전체6축 업데이트 결과 (LR {primary_lr:g})

아래는 업데이트 배치 {settings['repeats']}개의 평균이다. `동시 악화`는 T2 업데이트 배치와 별도 평가 배치의 FM 손실이 모두 감소하면서 T1 중앙 방향 오차·양의 안쪽 오차·평면 RMSE가 모두 증가한 조건이다. 유의성 검정이나 실물 성공률 판정이 아니다.

{chr(10).join(table)}

검사한 두 LR와 모든 업데이트 배치에서 위 동시 악화 조건을 만족한 색상: **{', '.join(consistent) if consistent else '없음'}**. 이는 표본 내 일관성이고, 통계적 유의성이나 모든 상태에서의 재현성을 뜻하지 않는다.

## 팔·그리퍼 손실 분리

아래는 LR {primary_lr:g}에서 Task1 중앙 방향 오차 변화의 평균이다. 양수는 중앙 방향, 음수는 반대 방향이다. 각 조건은 원본에서 독립적으로 시작했고 차례로 누적하지 않았다.

{chr(10).join(component_table)}

## 해석 범위

이 검사는 특정 Task2 업데이트가 현재575의 Task1 예측을 바꾸는 국소적 개입 실험이다. 과거575 학습에서 실제로 동일한 업데이트가 있었는지, 누적된 중앙 편향의 주원인이 이것인지, 어느 층이 원인인지, 실제 블록 배치가 악화되는지는 입증하지 않는다. fresh AdamW는 과거 optimizer moments를 재현하지 않는다.

첫 시험의 LR2e-6은 Task2 업데이트 배치 자체의 손실도 증가시켰다. 이를 Task1 간섭 증거로 사용하지 않고, 업데이트 배치 자체의 개선을 확인한 작은 두 LR로 본 검사를 진행했다. 작은 스텝 결과를 여러 스텝으로 선형 외삽하면 안 된다.

팔/그리퍼 조건은 서로 다른 목적함수와 Adam preconditioning을 사용하므로 효과의 기여율처럼 합산할 수 없다. 그리퍼 손실만으로 팔 경로가 변한다면 공유 신경망을 통한 결합의 증거지만, 실제 그리퍼 기구가 팔을 움직였다는 뜻은 아니다.

## 산출물

- `evaluation.csv`: 에피소드별 전후 값과 변화량.
- `updates.csv`: 업데이트 배치 손실 및 gradient/update norm.
- `paired_conditions.csv`: 각 업데이트 조건의 전이 지표와 동시 악화 판정.
- `paired_summary.csv`: 색상·목적함수·LR별 평균.
- `manifest.json`: 고정된 데이터 분리, 프레임, seed, 체크포인트 해시, 한계.
- `status.json`: 완료·원본 보존·복원 검증.
"""
    (out / "report.md").write_text(report)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5), constrained_layout=True)
    styles = [("full", "Full6", "#225ea8"), ("arm", "Arm5", "#e6550d"), ("gripper", "Gripper", "#238b45")]
    for i, (objective, label, color) in enumerate(styles):
        for ci, c in enumerate(colors):
            data = paired[(paired.color == c) & (paired.objective == objective) & (paired.lr == primary_lr)]
            for ax, metric in zip(axes, ["t1_center_delta_mm", "t2_eval_full_change_pct"], strict=True):
                x = ci + (i - 1) * .22
                ax.scatter([x] * len(data), data[metric], s=35, color=color, alpha=.6)
                ax.plot([x - .07, x + .07], [data[metric].mean()] * 2, color=color, lw=3,
                        label=label if ci == 0 else None)
    for ax in axes:
        ax.axhline(0, color="black", lw=.8)
        ax.set_xticks(range(len(colors)), colors)
        ax.legend()
    axes[0].set_ylabel("Change in T1 centerward error (mm)")
    axes[1].set_ylabel("Change in T2 evaluation FM loss (%)")
    axes[0].set_title("Positive = toward stack reference")
    axes[1].set_title("Negative = lower offline loss")
    fig.suptitle(f"Original575: one fresh AdamW step, LR={primary_lr:g}; dots = update batches")
    fig.savefig(out / "transfer.png", dpi=180)
    fig.savefig(out / "transfer.pdf")
    print(primary[["t2_eval_full_change_pct", "t1_center_delta_mm", "t1_planar_rmse_delta_mm", "joint_adverse_signature"]].to_string())


if __name__ == "__main__":
    main()
