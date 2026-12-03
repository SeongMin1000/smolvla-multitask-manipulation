from pathlib import Path
import numpy as np
import pandas as pd

out=Path(__file__).resolve().parent
df=pd.read_csv(out/'predictions.csv')
models=('575','865','725_ON','755_OFF','755_ON')
rows=[]
for (source,name),g in df.groupby(['source','model']):
    cols=['error_mm','planar_mm','error3d_mm','fm']
    macro=g.groupby('color')[cols].mean().mean()
    ref=g[g.demo_mm < -10]
    rows.append(dict(source=source,model=name,scenes=len(g),**macro.to_dict(),
                     abs_axis_mm=g.error_mm.abs().groupby(g.color).mean().mean(),ge20=int((g.error_mm>=20).sum()),
                     eligible_10=len(ref),opposite_10=int((ref.motion_mm>10).sum())))
summary=pd.DataFrame(rows)
summary.to_csv(out/'summary.csv',index=False)
print(summary.round(3).to_string(index=False))
pairs=[]
for source,s in df.groupby('source'):
    target=120 if source=='later' else 150 if source=='original' else 60
    for m in models: assert len(s[s.model==m])==target
    for metric in ['error_mm','error3d_mm','planar_mm']:
        v=s.pivot(index=['ep','color'],columns='model',values=metric)
        assert not v.isna().any().any()
        for a,b in [('575','755_ON'),('575','725_ON'),('865','755_ON'),('755_OFF','755_ON')]:
            delta=(v[b]-v[a]).unstack('color')
            rng=np.random.default_rng(120)
            def sample(values):
                return rng.choice(values,size=(5000,len(values)),replace=True).mean(axis=1)
            if source=='later':
                boot=np.mean([sample(delta[c].dropna().to_numpy()) for c in delta],axis=0)
            else:
                assert delta.notna().all().all()
                boot=sample(delta.mean(axis=1).to_numpy())
            lo,hi=np.quantile(boot,[.025,.975])
            pairs.append(dict(source=source,metric=metric,reference=a,candidate=b,
                              diff=delta.mean().mean(),lo=lo,hi=hi))
pd.DataFrame(pairs).to_csv(out/'paired_differences.csv',index=False)
if (out/'sweep_complete.json').exists():
    s=pd.read_csv(out/'sweep.csv')
    results=s.groupby(['source','lead','color','model'])[['error_mm','motion_mm']].mean().groupby(['source','lead','model']).mean()
    expected=3*(117+150)*2
    assert len(s)==expected
    results.to_csv(out/'sweep_summary.csv')
    print(results.round(2).to_string())
