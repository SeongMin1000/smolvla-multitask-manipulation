"""Plot every paired observation and show one exposure-selected pair of native wrist frames."""
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties
import numpy as np
import pandas as pd
from PIL import Image
from frames import OUT, CACHE

font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams["font.family"] = font.get_name()
df = pd.read_csv(OUT / "paired_results.csv")
report = json.loads((OUT / "summary.json").read_text())
visible = df[df.manual_both_gaps_at_least_2pp]
gap = visible[["manual_block_gap_pp", "manual_border_reduction_pp"]].abs().min(axis=1)
example = visible.loc[gap.idxmax()]
high, low = (example.hi, example.lo) if example.manual_block_gap_pp > 0 else (example.lo, example.hi)
fig = plt.figure(figsize=(10, 7.2), layout="constrained")
gs = fig.add_gridspec(2, 2, height_ratios=(1.1, 1))
for col, (ep, label) in enumerate(((low, "블록이 작고 목표선이 더 보인 장면"), (high, "블록이 크고 목표선이 덜 보인 장면"))):
    ax = fig.add_subplot(gs[0, col])
    ax.imshow(Image.open(CACHE / f"{ep:03}_{example.color}.png"))
    ax.set_title(f"{label}\n{example.color} · EP {ep}")
    ax.axis("off")
ax = fig.add_subplot(gs[1, :])
rng = np.random.default_rng(817)
for j, (vals, summary, label) in enumerate((
    (df.delta_mm, report["auto"], "자동 기준 53쌍"),
    (visible.manual_oriented_delta_mm, report["manual_audit"]["gaps_both_at_least_2pp"], "윤곽 차이 2%p 이상 17쌍"),
)):
    ax.scatter(vals, j+rng.uniform(-.13, .13, len(vals)), s=18, color="#7888a2", alpha=.64, zorder=2)
    lo, hi = summary["ci95_mm"]
    ax.plot([lo, hi], [j, j], color="#202c3c", lw=3, zorder=3)
    ax.plot(summary["mean_mm"], j, "D", color="#be4e22", markersize=7, zorder=4)
ax.axvline(0, ls="--", color="#60656d", lw=1)
ax.set_yticks([0, 1], ["자동 기준 53쌍", "윤곽 차이 2%p 이상 17쌍"])
ax.set_ylim(1.5, -.5)
ax.set_xlabel("블록이 더 크게 보일 때 슬롯·적층 지시의 예측 간격 변화 (mm)\n음수면 두 지시의 예측이 더 가까워짐")
ax.set_title("점 하나는 한 쌍의 실제 시연 · 마름모는 평균 · 가로선은 95% 부트스트랩 구간", fontsize=11)
for edge in ("left", "right", "top"):
    ax.spines[edge].set_visible(False)
fig.suptitle("575 모델의 놓기 직전 손목 시야와 지시별 예측", fontsize=17)
fig.savefig(OUT / "visibility_comparison.png", dpi=150)
