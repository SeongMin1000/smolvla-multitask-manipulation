#!/usr/bin/env python3
"""Run the same FK direction diagnostic after the pending OFF pipeline finishes."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

root = Path('/home/eslab/lerobot')
pipeline = root/'outputs/train/smolvla_822base_branch247_samecolor_pcgrad_OFF_expertonly_lr2e6_15k_seed42'
status_path = root/'outputs/initial_pcgrad_off_preflight_20261015/direction_queue_status.json'
deadline = time.monotonic()+24*3600
os.chdir(root)
os.environ['MPLCONFIGDIR'] = '/tmp/smolvla-direction-mpl'
while time.monotonic()<deadline:
    status = json.loads((pipeline/'status.json').read_text())
    if status['state']=='failed':
        status_path.write_text(json.dumps(dict(state='blocked_by_failed_training_pipeline',pipeline_status=status),indent=2))
        sys.exit(1)
    if status['state']=='complete':
        status_path.write_text(json.dumps(dict(state='running'),indent=2))
        result = subprocess.run([sys.executable,str(root/'project/scripts/tools/analyze_smolvla_descent_slot_direction.py'),
            '--evaluation',str(pipeline/'evaluation'),
            '--urdf','/mnt/sda1/smolvla_rl/SO-ARM100/Simulation/SO101/so101_new_calib.urdf',
            '--output-dir',str(root/'outputs/descent_slot_direction_with_initial_off_20261015')])
        if result.returncode == 0:
            result = subprocess.run([sys.executable,str(root/'project/scripts/tools/compare_smolvla_single_chunk_direction.py'),
                '--evaluation',str(pipeline/'evaluation'),
                '--fk-output',str(root/'outputs/descent_slot_direction_with_initial_off_20261015'),
                '--urdf','/mnt/sda1/smolvla_rl/SO-ARM100/Simulation/SO101/so101_new_calib.urdf'])
        status_path.write_text(json.dumps(dict(state='complete' if result.returncode==0 else 'failed',returncode=result.returncode),indent=2))
        sys.exit(result.returncode)
    status_path.write_text(json.dumps(dict(state='waiting_for_off_model',pipeline_state=status['state']),indent=2))
    time.sleep(30)
status_path.write_text(json.dumps(dict(state='timeout_after_24h'),indent=2))
sys.exit(1)
