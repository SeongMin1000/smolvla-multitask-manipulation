#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
export PYTHONPATH="${PWD}/src${PYTHONPATH:+:${PYTHONPATH}}"
export MUJOCO_GL=egl
export NUMBA_CACHE_DIR=/tmp/numba-five-block
export OMP_NUM_THREADS=2
export UV_NO_CACHE=1
uv run --no-project --python /home/eslab/miniconda3/envs/flowvla/bin/python python -u - "$@" <<'PY'
import hashlib
import json
import runpy
import sys
from pathlib import Path
import lerobot.grad_project.simulation as simulation

output = Path('/mnt/sda1/lerobot_experiments/panda_adaptive_fixedhover_500ep_20261119')
snapshot = output / 'source_snapshot'
protocol = json.loads((output / 'protocol.json').read_text())
assert protocol['fps'] == 20
for name, expected in protocol['source_sha256'].items():
    assert hashlib.sha256((snapshot / name).read_bytes()).hexdigest() == expected, name
# Resolve every frozen simulation module from the original20Hz snapshot.
# Current30Hz source remains available separately and is not overwritten.
simulation.__path__.insert(0, str(snapshot))
sys.argv = ['collect_adaptive_scenarios', '--output', str(output), '--resume', *sys.argv[1:]]
print('[resume20Hz] verified original source snapshot; preserving88 completed episodes', flush=True)
runpy.run_module('lerobot.grad_project.simulation.collect_adaptive_scenarios', run_name='__main__')
PY
