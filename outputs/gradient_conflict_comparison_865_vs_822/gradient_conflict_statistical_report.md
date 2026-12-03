# SmolVLA Multi-Task Gradient Interference Statistical Report (865ep Baseline vs 822ep Primary)

**Generated without additional autograd computation**, utilizing strictly the raw $N=15$ repeat records stored in `gradient_cosine_comparison_865_vs_822.csv`.

---

## 1. Repeat Count Verification ($N=15$)
- **Data Source**: `outputs/gradient_conflict_comparison_865_vs_822/gradient_cosine_comparison_865_vs_822.csv`
- **Total Records**: 1,800 rows (excluding header)
- **Condition Groups**: 120 groups ($2\text{ models} \times 3\text{ comparison types} \times 5\text{ colors} \times 4\text{ phases}$)
- **Verification Status**: **100% Verified**. Every condition group contains exactly $N=15$ independent repeat records.
- **Statistical Framework**: Student's $t$-distribution critical value with $\nu = N - 1 = 14$ degrees of freedom at $\alpha = 0.05$ (two-tailed 95% confidence interval):
  $$t_{0.975, 14} = 2.1448$$
  *(Note: Python environment lacks `scipy.stats`; exact mathematical lookup $t=2.1448$ is applied.)*

---

## 2. Detailed Statistics for 4 Critical Conditions (822ep Primary)

### ① 822 Green MID
- **N**: 15
- **raw cosines**: `[-0.5663, -0.5295, -0.3981, -0.3513, -0.1658, -0.4383, -0.2623, +0.0031, -0.2614, -0.1978, -0.3266, -0.5222, -0.4564, -0.3001, -0.7327]`
- **mean**: `-0.3671`
- **std**: `0.1837` (standard error: `0.0474`)
- **95% CI**: `[-0.4688, -0.2653]` *(Upper bound is strictly and deeply negative)*
- **min / max**: `-0.7327` / `+0.0031`
- **median (Q1, Q3)**: `-0.3513` (`-0.4893`, `-0.2618`)
- **negative count**: `14 / 15` (**93.3%**)
- **positive count**: `1 / 15` (**6.7%**)
- **gradient norms**: $\|g_{T1}\| = 1.038 \pm 0.236$, $\|g_{T2}\| = 2.311 \pm 0.354$
- **norm ratio (T1/T2)**: `0.46 ± 0.14` (95% CI `[0.38, 0.54]`)

### ② 822 Green LATE
- **N**: 15
- **raw cosines**: `[-0.1652, +0.0225, -0.2738, -0.4283, -0.3233, +0.2220, +0.0945, -0.0081, +0.0398, -0.2375, +0.1513, -0.0288, -0.1308, -0.4773, -0.1314]`
- **mean**: `-0.1116`
- **std**: `0.2081` (standard error: `0.0537`)
- **95% CI**: `[-0.2269, +0.0036]` *(Slightly crosses zero)*
- **min / max**: `-0.4773` / `+0.2220`
- **median (Q1, Q3)**: `-0.1308` (`-0.2557`, `+0.0311`)
- **negative count**: `10 / 15` (**66.7%**)
- **positive count**: `5 / 15` (**33.3%**)
- **gradient norms**: $\|g_{T1}\| = 1.026 \pm 0.299$, $\|g_{T2}\| = 2.343 \pm 0.821$
- **norm ratio (T1/T2)**: `0.47 ± 0.16` (95% CI `[0.38, 0.56]`)

### ③ 822 Wood MID
- **N**: 15
- **raw cosines**: `[+0.1893, +0.0730, +0.0148, -0.0226, +0.0017, -0.2538, -0.1339, +0.2166, +0.1550, -0.1812, -0.0825, -0.3378, +0.1354, -0.1856, -0.0450]`
- **mean**: `-0.0304`
- **std**: `0.1669` (standard error: `0.0431`)
- **95% CI**: `[-0.1229, +0.0620]` *(Wide span centered around zero)*
- **min / max**: `-0.3378` / `+0.2166`
- **median (Q1, Q3)**: `-0.0226` (`-0.1575`, `+0.1042`)
- **negative count**: `8 / 15` (**53.3%**)
- **positive count**: `7 / 15` (**46.7%**)
- **gradient norms**: $\|g_{T1}\| = 0.861 \pm 0.218$, $\|g_{T2}\| = 1.689 \pm 0.566$
- **norm ratio (T1/T2)**: `0.54 ± 0.14` (95% CI `[0.46, 0.61]`)

### ④ 822 Wood LATE
- **N**: 15
- **raw cosines**: `[+0.0889, -0.5530, +0.3093, -0.0301, -0.5733, +0.1558, -0.6368, -0.0774, -0.0445, +0.4064, +0.3796, -0.1767, +0.0806, -0.1815, +0.0465]`
- **mean**: `-0.0537`
- **std**: `0.3290` (standard error: `0.0849`)
- **95% CI**: `[-0.2359, +0.1285]` *(Substantial variance, zero included)*
- **min / max**: `-0.6368` / `+0.4064`
- **median (Q1, Q3)**: `-0.0301` (`-0.1791`, `+0.1224`)
- **negative count**: `8 / 15` (**53.3%**)
- **positive count**: `7 / 15` (**46.7%**)
- **gradient norms**: $\|g_{T1}\| = 1.324 \pm 0.620$, $\|g_{T2}\| = 2.509 \pm 1.016$
- **norm ratio (T1/T2)**: `0.58 ± 0.34` (95% CI `[0.40, 0.77]`)

---

## 3. Red / Blue Control Comparison (MID & LATE Phases)

| Phase | Color | Mean Cosine | 95% Confidence Interval | Negative Count | Negative Fraction | Norm Ratio ($\|g_{T1}\|/\|g_{T2}\|$) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **MID** | **Red** (Control) | **+0.1201** | `[+0.0071, +0.2330]` | 3 / 15 | 20.0% | 0.35 |
| | **Blue** (Control) | **+0.1014** | `[-0.0122, +0.2149]` | 3 / 15 | 20.0% | 0.96 |
| | **Wood** | **-0.0304** | `[-0.1229, +0.0620]` | 8 / 15 | 53.3% | 0.54 |
| | **Green** | **-0.3671** | `[-0.4688, -0.2653]` | **14 / 15** | **93.3%** | 0.46 |
| **LATE** | **Red** (Control) | **-0.0129** | `[-0.1729, +0.1471]` | 8 / 15 | 53.3% | 0.53 |
| | **Blue** (Control) | **+0.0883** | `[-0.0344, +0.2109]` | 6 / 15 | 40.0% | 1.20 |
| | **Wood** | **-0.0537** | `[-0.2359, +0.1285]` | 8 / 15 | 53.3% | 0.58 |
| | **Green** | **-0.1116** | `[-0.2269, +0.0036]` | 10 / 15 | 66.7% | 0.47 |

---

## 4. Within-Task Baseline vs Cross-Task Comparison

### Green (MID Phase, 822 Primary)
| Condition | Comparison | Mean Cosine | 95% Confidence Interval | Neg Count | Neg Fraction |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **T1 Green (A vs B)** | Within-Task 1 | **+0.5913** | `[+0.5093, +0.6732]` | **0 / 15** | **0.0%** |
| **T2 Green (A vs B)** | Within-Task 2 | **+0.6813** | `[+0.6029, +0.7597]` | **0 / 15** | **0.0%** |
| **T1 Green vs T2 Green** | Cross-Task | **-0.3671** | `[-0.4688, -0.2653]` | **14 / 15** | **93.3%** |

*Within-task batches are uniformly and strongly aligned ($+0.59 \sim +0.68$, zero negative samples), whereas cross-task demonstrates sharp, consistent opposition ($-0.37$, 93.3% negative).*

### Wood (MID & LATE Phases, 822 Primary)
| Phase | Condition | Comparison | Mean Cosine | 95% Confidence Interval | Neg Count | Neg Fraction |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: |
| **MID** | T1 Wood (A vs B) | Within-Task 1 | **+0.3865** | `[+0.2737, +0.4994]` | 0 / 15 | 0.0% |
| | T2 Wood (A vs B) | Within-Task 2 | **+0.3937** | `[+0.2262, +0.5611]` | 3 / 15 | 20.0% |
| | T1 Wood vs T2 Wood | Cross-Task | **-0.0304** | `[-0.1229, +0.0620]` | 8 / 15 | 53.3% |
| **LATE** | T1 Wood (A vs B) | Within-Task 1 | **+0.4467** | `[+0.2552, +0.6381]` | 2 / 15 | 13.3% |
| | T2 Wood (A vs B) | Within-Task 2 | **+0.4514** | `[+0.2877, +0.6151]` | 2 / 15 | 13.3% |
| | T1 Wood vs T2 Wood | Cross-Task | **-0.0537** | `[-0.2359, +0.1285]` | 8 / 15 | 53.3% |

---

## 5. Gradient Norm Distribution: 865 Baseline vs 822 Primary

| Color | Model | Phase | $\|g_{T1}\|$ Mean [95% CI] | $\|g_{T2}\|$ Mean [95% CI] | Norm Ratio Mean [95% CI] |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Red** | **865** | WHOLE | $1.049\text{ }[0.869, 1.229]$ | **$10.437\text{ }[9.719, 11.155]$** | $0.10\text{ }[0.08, 0.12]$ |
| | **822** | WHOLE | $1.030\text{ }[0.890, 1.170]$ | **$2.057\text{ }[1.795, 2.320]$** | $0.53\text{ }[0.42, 0.64]$ |
| **Wood** | **865** | WHOLE | $0.964\text{ }[0.843, 1.084]$ | **$7.219\text{ }[6.668, 7.771]$** | $0.13\text{ }[0.12, 0.15]$ |
| | **822** | WHOLE | $1.062\text{ }[0.938, 1.185]$ | **$1.792\text{ }[1.522, 2.062]$** | $0.61\text{ }[0.55, 0.68]$ |
| **Green** | **865** | WHOLE | $1.014\text{ }[0.843, 1.185]$ | **$12.058\text{ }[11.322, 12.793]$** | $0.08\text{ }[0.07, 0.10]$ |
| | **822** | WHOLE | $1.065\text{ }[0.878, 1.253]$ | **$2.433\text{ }[2.111, 2.754]$** | $0.47\text{ }[0.35, 0.60]$ |
