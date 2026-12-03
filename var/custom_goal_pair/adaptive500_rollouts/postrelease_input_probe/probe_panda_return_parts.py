from pathlib import Path
import json
import numpy as np
import torch
from PIL import Image
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from lerobot.policies.factory import make_pre_post_processors
out=Path('var/custom_goal_pair/adaptive500_rollouts/postrelease_input_probe')
meta=json.loads((out/'complete.json').read_text())
pred=json.loads((out/'predictions.json').read_text())
manifest=json.loads((Path(meta['checkpoint']).parents[3]/'split.json').read_text())
p=SmolVLAPolicy.from_pretrained(meta['checkpoint']).float().cuda().eval()
pre,post=make_pre_post_processors(p.config,pretrained_path=meta['checkpoint'])
parts={'base':[], 'jaw':['jaw'], 'pose':['pose'],'state':['pose','jaw'],'top':['top'],'wrist':['wrist'],'images':['top','wrist'],'jaw_wrist':['jaw','wrist'],'all':['pose','jaw','top','wrist']}
reports=[]
for ei in (180,390,50):
 e=next(x for x in manifest['episodes'] if x['episode_index']==ei)
 refs={}
 for label in ['expert_return_start','rollout_after50']:
  refs[label]=[x for x in pred if x['episode']==ei and x['label']==label]
 def inputs(label):
  s=np.array(refs[label][0]['state'],np.float32)
  cams=np.split(np.array(Image.open(out/f'{ei}_{label}.png').convert('RGB')),2,axis=1)
  return dict(pose=s[:6],jaw=s[6:],top=cams[0],wrist=cams[1])
 for k,mask in parts.items():
  inp=inputs('rollout_after50'); expert=inputs('expert_return_start')
  inp.update({key:expert[key] for key in mask})
  batch={'observation.state':torch.from_numpy(np.r_[inp['pose'],inp['jaw']])[None],'task':[e['prompt']]}
  for i,c in enumerate(('top','wrist'),1): batch[f'observation.images.camera{i}']=torch.from_numpy(inp[c].copy()).permute(2,0,1)[None].float()/255
  ds=[]
  for j,seed in enumerate(meta['seeds']):
   torch.manual_seed(seed); noise=p.model.sample_noise((1,50,p.config.max_action_dim),'cuda');p.reset()
   with torch.no_grad(),torch.autocast('cuda',dtype=torch.bfloat16): a=post(p.predict_action_chunk(pre(batch),noise=noise))[0].float().cpu().numpy()
   if k in ('base','all'):
    np.testing.assert_allclose(a,refs['rollout_after50' if k=='base' else 'expert_return_start'][j]['actions'],rtol=0,atol=1e-4)
   a=np.clip(a,-1,1);ds.append([float(a[:,2].mean()),float(a[:,-1].mean())])
  print(ei,k,np.round(ds,3).tolist(),flush=True); reports.append(dict(episode=ei,replaced=k,z_grip=ds))
(out/'input_swap_results.json').write_text(json.dumps(reports,indent=2))
