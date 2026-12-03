import json
import time
from pathlib import Path
import wandb

source = Path('/mnt/sda1/lerobot_experiments/panda_adaptive500_expertonly_150k_20261120/train')
config = json.loads((source/'run.json').read_text())
keys = ['base','revision','steps','effective_batch','microbatch','accumulation','task_samples_per_step','peak_lr','minimum_lr','warmup','precision','trainable_parameters']
run = wandb.init(entity='eslabtailscale-eslab', project='panda500-smolvla', id='panda500expert20261120', name='Panda-500ep-expert-only-150k-20261120', resume='allow', mode='online', config={k: config[k] for k in keys}, save_code=False, settings=wandb.Settings(disable_git=True,console='off',x_disable_stats=True,x_disable_meta=True))
print(run.url, flush=True)
run.define_metric('training_step')
for prefix in ['train', 'validation']:
    run.define_metric(prefix+'/*', step_metric='training_step')
next_index = run.step
with (source/'metrics.jsonl').open() as stream:
    index = 0
    while True:
        position = stream.tell()
        line = stream.readline()
        if not line.endswith('\n'):
            stream.seek(position)
            time.sleep(5)
            continue
        record = json.loads(line)
        step = record['step']
        metrics = {'training_step': step}
        for name in ['loss','lr','grad_norm','elapsed_s','peak_allocated_gib','action_output_weight_change']:
            if name in record:
                metrics['train/'+name] = record[name]
        for task, loss in record.get('validation', {}).items():
            metrics['validation/'+task+'_loss'] = loss
        if index >= next_index:
            run.log(metrics, step=index)
        index += 1
        if step == config['steps'] and 'validation' in record:
            break
run.finish()
