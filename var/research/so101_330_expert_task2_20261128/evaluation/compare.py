"""Compare matched forecast errors using episodes as bootstrap units."""
from pathlib import Path
import numpy as np
import pandas as pd

out = Path(__file__).resolve().parent
old = out.parents[1] / 'so101_330_task2_loss_ablation_20261127' / 'evaluation'
frames = {}
for method, directory in [('full_ft', old), ('expert_only', out)]:
    for arm in ['OFF', 'ON']:
        frame = pd.read_csv(directory / f'{arm}_010000.csv').set_index(['source', 'ep', 'color']).sort_index()
        assert frame.index.is_unique and np.isfinite(frame[['demo_mm', 'motion_mm', 'error_mm']]).all().all()
        assert np.allclose(frame.motion_mm - frame.demo_mm, frame.error_mm)
        if frames:
            ref = next(iter(frames.values()))
            assert frame.index.equals(ref.index) and np.allclose(frame.demo_mm, ref.demo_mm, atol=1e-5)
        frames[method, arm] = frame
rows = []
for source in ['later', 'original']:
    for method in ['full_ft', 'expert_only']:
        a, b = (frames[method, arm].loc[source] for arm in ['OFF', 'ON'])
        delta = (b.error_mm - a.error_mm).unstack('color')
        rng = np.random.default_rng(1000)
        def episode_means(values):
            return rng.choice(values, size=(8000, len(values)), replace=True).mean(axis=1)
        if source == 'original':
            assert delta.notna().all().all()
            samples = episode_means(delta.mean(axis=1))
        else:
            assert (delta.notna().sum(axis=1) == 1).all()
            samples = np.mean([episode_means(delta[c].dropna()) for c in delta], axis=0)
        low, high = np.quantile(samples, [.025,.975])
        rows.append(dict(source=source, method=method, scenes=len(a), episodes=len(delta),
                         a_mm=a.groupby(level='color').error_mm.mean().mean(),
                         b_mm=b.groupby(level='color').error_mm.mean().mean(),
                         b_minus_a_mm=delta.mean().mean(), paired_lower=low, paired_upper=high,
                         eligible=int((a.demo_mm < -10).sum()),
                         a_opposite=int(((a.demo_mm < -10) & (a.motion_mm > 10)).sum()),
                         b_opposite=int(((b.demo_mm < -10) & (b.motion_mm > 10)).sum())))
result = pd.DataFrame(rows)
result.to_csv(out / 'paired_comparison.csv', index=False)
print(result.to_string(index=False))
