import base64
import hashlib
import json
import shutil
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import wandb

root=Path('/mnt/sda1/lerobot_experiments/865_history_checkpoints_20261017')
root.mkdir(exist_ok=True)
final=Path('/home/eslab/.cache/huggingface/hub/models--eslab1234--smolvla_multitask_5blocks_v3_865ep_trimmed_from575_285k_fullft_lr1e5_150k/snapshots/eb236b515e2cc0e1e8d479d455aa733ec9eaaca9')
prefix='eslabtailscale-eslab/lerobot-so101-grad/policy_smolvla-seed_1000-dataset_eslab1234_multitask_5blocks_v3_865ep_trimmed_merged-'
api=wandb.Api(timeout=30)
last=api.artifact(prefix+'150000:v0')
md5=hashlib.md5()
with (final/'model.safetensors').open('rb') as f:
    for chunk in iter(lambda:f.read(8*1024*1024),b''):md5.update(chunk)
assert base64.b64encode(md5.digest()).decode()==last.manifest.entries['model.safetensors'].digest
print('Verified local865 is exactly the150k artifact.',flush=True)

def recover(step):
    start=time.monotonic();dest=root/f'{step:06d}';dest.mkdir(exist_ok=True)
    artifact=wandb.Api(timeout=30).artifact(prefix+f'{step:06d}:v0')
    print('Downloading',step,flush=True)
    artifact.download(root=str(dest))
    for path in final.iterdir():
        if path.name not in ['model.safetensors','train_config.json'] and path.is_file():shutil.copyfile(path,dest/path.name)
    record=dict(step=step,artifact=artifact.qualified_name,weight_digest=artifact.manifest.entries['model.safetensors'].digest,
                sidecars=str(final),note='Inference config and fixed865 normalizers copied from the final checkpoint of the same training run. No optimizer state available in these model artifacts.')
    (dest/'recovery_provenance.json').write_text(json.dumps(record,indent=2)+'\n')
    print('Recovered',step,'seconds',round(time.monotonic()-start,1),flush=True)
    return record

with ThreadPoolExecutor(max_workers=2) as pool:results=list(pool.map(recover,[10000,50000,100000]))
(root/'recovery_manifest.json').write_text(json.dumps(results,indent=2)+'\n')
print('Recovery complete.',flush=True)
