import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, '/home/eslab/lerobot/project/scripts/tools')
from analyze_smolvla_descent_slot_direction import URDFFK
from analyze_smolvla_transport_direction import table

root = Path('/home/eslab/lerobot/outputs/train/smolvla_822base_branch247_fp32_validmean_pair_v1')
main = root/'module_pcgrad_screen_v1_20261016'
small = root/'module_pcgrad_screen_lr1e7_v1_20261016'
assert (main/'COMPLETE').exists() and (small/'COMPLETE').exists()
a, b = [json.loads((p/'manifest.json').read_text()) for p in [main, small]]
assert a['plan'] == b['plan'] and a['model_audit'] == b['model_audit']
geometry = json.loads((root/'direction_evaluation/validation.json').read_text())
fk = URDFFK(geometry['urdf']); checks = fk.validate()
normal = np.array(geometry['table_plane_normal']); plane = np.eye(3)-np.outer(normal, normal)
slots = pd.read_csv(root/'direction_evaluation/task1_slot_references.csv')
slots = slots[(slots.source=='branch') & (slots.tcp_local_z_offset_m==0)].set_index('color')
parts = {}
for task in ['Task1','Task2']:
    raw = table(Path(json.loads((root/'full_descent_qualified_branch_v2_20261016/manifest.json').read_text())['dataset_roots'][task.lower()]))
    parts[task] = {int(ep): np.stack(v.sort_values('frame_index').action) for ep,v in raw.groupby('episode_index')}
data = pd.read_csv(small/'forecast_scores.csv', dtype={'model':str})
keys = ['model','condition','candidate','task','episode','noise_draw']
assert len(data)==2880 and not data.duplicated(keys).any()
indexed = data.set_index(keys)
max_error = 0.
forecasts = 0
for model in ['865','822']:
    for condition in range(30):
        contexts = json.loads((small/f'{model}_{condition:03d}_contexts.json').read_text())
        saved = np.load(small/f'{model}_{condition:03d}_actions.npz')
        assert set(saved.files)=={'BEFORE','OFF','GLOBAL','MODULE'} and len(contexts)==12
        for candidate in saved.files:
            predictions = saved[candidate]
            assert predictions.shape==(12,50,6) and np.isfinite(predictions).all()
            for prediction,c in zip(predictions,contexts,strict=True):
                frame,offset=c['frame'],c['release_offset']
                assert offset>=14
                truth=parts[c['task']][c['episode']][frame:frame+c['horizon']]
                begin,end=offset-14,offset+1
                error=((fk.points(prediction[:c['horizon']])-fk.points(truth))@plane*1000)[begin:end]
                # Direct independent arithmetic, without importing the scorer.
                expected={'planar_rmse_mm':float(np.sqrt(np.mean(np.sum(error**2,axis=1)))),
                          'arm_rmse_deg':float(np.sqrt(np.mean((prediction[begin:end,:5]-truth[begin:end,:5])**2)))}
                if c['task']=='Task2':
                    slot=slots.loc[c['color'],['x_m','y_m','z_m']].to_numpy(float)
                    axis=plane@(slot-fk.points(truth[offset]))
                    if np.linalg.norm(axis)>.005:
                        signed=error@(axis/np.linalg.norm(axis))
                        expected.update(signed_toward_slot_mm=float(np.mean(signed)),
                                        along_slot_mae_mm=float(np.mean(np.abs(signed))),
                                        positive_slot_error_mm=float(np.mean(np.maximum(0,signed))))
                actual=indexed.loc[(model,condition,candidate,c['task'],c['episode'],c['noise_draw'])]
                max_error=max(max_error,*[abs(actual[k]-v) for k,v in expected.items()])
                forecasts+=1
assert forecasts==2880 and max_error<1e-9
old_data=pd.read_csv(main/'forecast_scores.csv',dtype={'model':str}).set_index(keys).sort_index()
new_data=data.set_index(keys).sort_index()
old_before=old_data.xs('BEFORE',level='candidate')
new_before=new_data.xs('BEFORE',level='candidate')
columns=['planar_rmse_mm','arm_rmse_deg','gripper_mae','signed_toward_slot_mm','along_slot_mae_mm']
np.testing.assert_allclose(old_before[columns],new_before[columns],atol=1e-12,rtol=0,equal_nan=True)
old_geom=pd.read_csv(main/'update_geometry.csv').sort_values(['model','condition'])
new_geom=pd.read_csv(small/'update_geometry.csv').sort_values(['model','condition'])
for col in ['global_cosine','global_conflict','negative_modules','update_loss_Task1','update_loss_Task2']:
    np.testing.assert_allclose(old_geom[col],new_geom[col],atol=1e-12,rtol=0)
checks.update(independently_recomputed_forecasts=forecasts,
              independent_metric_max_abs_error=max_error,
              learning_rate_runs_same_plan_initial_predictions_and_gradients=True,
              action_arrays_finite=True, no_duplicate_scoring_keys=True,
              interpretation='Independent arithmetic checks the offline command metrics, not URDF-to-hardware identity or physical success.')
(small/'independent_validation.json').write_text(json.dumps(checks,indent=2))
(small/'independent_validation.py').write_bytes(Path(__file__).read_bytes())
print(json.dumps(checks,indent=2))
