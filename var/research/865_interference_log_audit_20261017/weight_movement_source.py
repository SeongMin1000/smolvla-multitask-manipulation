import json
from collections import defaultdict
from pathlib import Path

import pandas as pd
import torch
from safetensors import safe_open

torch.set_num_threads(4)
out=Path('/home/eslab/lerobot/var/research/865_interference_log_audit_20261017')
base=Path('/home/eslab/lerobot/outputs/train/smolvla_multitask_5blocks_v3_575ep_fullft_b16_300k/checkpoints/285000/pretrained_model')
final=Path('/home/eslab/.cache/huggingface/hub/models--eslab1234--smolvla_multitask_5blocks_v3_865ep_trimmed_from575_285k_fullft_lr1e5_150k/snapshots/eb236b515e2cc0e1e8d479d455aa733ec9eaaca9')

def group(name):
    if '.vision_model.' in name:return 'vision_encoder'
    if '.vlm.' in name:return 'VLM_language_and_connector'
    if '.lm_expert.' in name:return 'action_expert_transformer'
    if 'state_proj' in name:return 'state_projection'
    return 'action_input_output_time_projections'

rows=[]
with safe_open(base/'model.safetensors',framework='pt',device='cpu') as a,safe_open(final/'model.safetensors',framework='pt',device='cpu') as b:
    assert set(a.keys())==set(b.keys())
    for name in a.keys():
        av=a.get_tensor(name);bv=b.get_tensor(name)
        assert av.shape==bv.shape
        x=av.float().reshape(-1);y=bv.float().reshape(-1)
        changed=0;old_sq=delta_sq=0.
        for begin in range(0,x.numel(),2_000_000):
            old=x[begin:begin+2_000_000];new=y[begin:begin+2_000_000];delta=new-old
            changed+=int((new!=old).sum());old_sq+=float(old.square().sum(dtype=torch.float64));delta_sq+=float(delta.square().sum(dtype=torch.float64))
        rows.append(dict(tensor=name,module=group(name),elements=x.numel(),changed_elements=changed,changed_tensor=changed>0,base_dtype=str(av.dtype),final_dtype=str(bv.dtype),base_norm_sq=old_sq,delta_norm_sq=delta_sq))
        del av,bv,x,y
f=pd.DataFrame(rows);f.to_csv(out/'575_to_865_tensor_movement.csv',index=False)
summary=f.groupby('module').agg(tensors=('tensor','size'),changed_tensors=('changed_tensor','sum'),elements=('elements','sum'),changed_elements=('changed_elements','sum'),base_norm_sq=('base_norm_sq','sum'),delta_norm_sq=('delta_norm_sq','sum'))
summary['changed_element_fraction']=summary.changed_elements/summary.elements
summary['relative_L2_movement']=(summary.delta_norm_sq/summary.base_norm_sq)**.5
summary.to_csv(out/'575_to_865_module_movement.csv')
print(summary.to_string())
norm=[]
for filename in ['policy_preprocessor_step_5_normalizer_processor.safetensors','policy_postprocessor_step_0_unnormalizer_processor.safetensors']:
    with safe_open(base/filename,framework='pt',device='cpu') as a,safe_open(final/filename,framework='pt',device='cpu') as b:
        assert set(a.keys())==set(b.keys())
        for key in a.keys():
            x=a.get_tensor(key).float();y=b.get_tensor(key).float()
            norm.append(dict(file=filename,key=key,same=torch.equal(x,y),max_abs_delta=float((x-y).abs().max())))
(out/'575_to_865_normalizer_comparison.json').write_text(json.dumps(norm,indent=2)+'\n')
print('normalizer states',len(norm),'identical',sum(v['same'] for v in norm))
print(json.dumps([v for v in norm if not v['same']],indent=2))
