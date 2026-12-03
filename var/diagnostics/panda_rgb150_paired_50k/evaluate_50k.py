"""Reuse the matched 10k/30k rollout protocol at the 50k checkpoint."""
import sys
from pathlib import Path

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "panda_rgb150_paired_10k_30k_30layouts"))
from evaluate import run

if __name__ == "__main__":
    import evaluate as previous
    task = sys.argv[1]
    shard = int(sys.argv[2])
    assert task in ("slot", "stack") and shard in (0, 1)
    previous.OUT = OUT
    previous.STEPS = (50000,)
    previous.SEEDS = range(120 + shard, 156, 2)
    run(50000, task)
