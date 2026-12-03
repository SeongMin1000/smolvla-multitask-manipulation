# 575-base PCGrad replication interim — 2026-10-20 17:25 KST

Completed training seeds: 1000 (original), 1001 (first additional pair). Seed1002 remains in progress and is excluded. Both prelocked checkpoints are retained in completed_seed_endpoints.csv; no checkpoint or seed selection.

Latest completed seed1001 at10k, lower is better:

| Endpoint | OFF | ON | ON versus OFF |
| --- | ---: | ---: | --- |
| Task1 whole-episode arm5 FM | 0.140383 | 0.136871 | 2.50% lower |
| Task2 whole-episode arm5 FM | 0.064227 | 0.068400 | 6.50% higher |
| Task2 refreshed descent arm5 FM | 0.038690 | 0.040336 | 4.25% higher |
| Task2 positive slotward FK error, mm | 2.2384 | 2.5946 | 0.3562 higher |
| Task2 descent planar RMSE, mm | 8.1157 | 8.4703 | 0.3545 higher |
| Task1 release planar RMSE, mm | 26.9025 | 25.7008 | 1.2017 lower |

Seed1001 Task2 full-descent positive slotward error by color, OFF→ON: Red1.4307→1.6870; Green1.8539→2.2489; Wood2.9051→3.6426; Yellow0.4600→0.5528; Blue4.5423→4.8417mm. All five color means are higher with ON. These are recorded-observation predicted-command FK errors, not actual block displacement.

At5k in seed1001: Task1/Task2 whole arm FM are respectively0.34%/0.78% lower with ON, and descent arm FM is1.72% lower. However slotward error is2.2403→2.5042mm and planar RMSE7.0636→7.4956mm, both higher. Earlier checkpoints do not establish the target bias improvement either.

Comparison with original seed1000: at10k Task1 whole arm FM decreases7.01% with ON, Task2 whole arm FM decreases9.21%; slotward error increases2.1604→2.4168mm. Thus the Task2 whole-episode arm-loss gain does not reproduce in the next completed seed. Task1 mean improvements persist in both completed seeds. Neither completed seed supports a mean Task2 slotward-bias reduction at either prelocked5k/10k checkpoint.

Controls verified: exact locked evaluation-context equality versus seed1000; matched10,000 training batches/augmentation/FM randomness/time/LR within seed1001; same parent initialization and recipe; actual differing final parameters; OFF0 versus ON2530 projections. Independent saved-FK recomputation discrepancy≤1.42e-14, per-axis/native scalar reduction discrepancy≤1.34e-7, and phase reconstructions pass. No new GPU evaluation or training change was needed for this interim readout.

Scope: two completed training seeds, repeatedly inspected fixed validation episodes and normalizer-statistics exposure,10k prefix. No claim of statistical significance across training seeds, universal PCGrad failure, physical success, or historical robot-failure causality. The last authorized pair continues; final three-seed aggregation remains pending.
