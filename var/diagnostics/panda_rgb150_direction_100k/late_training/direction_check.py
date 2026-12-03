"""First-order taskwise alignment of the unpreconditioned mean training gradient."""
import csv
from pathlib import Path

import numpy as np

out=Path(__file__).resolve().parent
run=Path("/mnt/sda1/lerobot_experiments/panda_rgb150_expert_only_100k_20261130")
with (run/"step_metrics.csv").open() as f:
    rows=list(csv.DictReader(f))
assert [int(r["step"]) for r in rows]==list(range(1,100001))
with (out/"mean_direction_check.csv").open("w") as f:
    w=csv.writer(f)
    w.writerow(["first_step","last_step","updates","negative_dot","negative_dot_both_descent",
                "mean_direction_uphill_slot","mean_direction_uphill_stack","near_zero_task_dot_at_1e-5"])
    for first,last in [(0,100000),*( (i,i+10000) for i in range(0,100000,10000) )]:
        group=rows[first:last]
        dot=np.array([float(r['dot']) for r in group])
        ns=np.array([float(r['slot_grad_norm']) for r in group])
        nt=np.array([float(r['stack_grad_norm']) for r in group])
        # Negative update is -g_mean; a positive dot predicts first-order loss reduction.
        slot_dot=(ns**2+dot)/2
        stack_dot=(nt**2+dot)/2
        neg=dot<0
        both=neg & (slot_dot>0) & (stack_dot>0)
        assert neg.sum()==both.sum()+(slot_dot<0).sum()+(stack_dot<0).sum()
        w.writerow([first+1,last,len(group),int(neg.sum()),int(both.sum()),int((slot_dot<0).sum()),
                    int((stack_dot<0).sum()),int(((np.abs(slot_dot)<1e-5)|(np.abs(stack_dot)<1e-5)).sum())])
