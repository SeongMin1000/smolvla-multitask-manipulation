"""Preserve a live run until its first checkpoint, then resume with microbatch 32."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import traceback


def process(pid):
    path = Path(f'/proc/{pid}')
    try:
        fields = (path / 'stat').read_text().rsplit(')', 1)[1].split()
        return {'state': fields[0], 'group': int(fields[2]), 'birth': fields[19],
                'command': (path / 'cmdline').read_bytes().replace(b'\0', b' ').decode()}
    except (FileNotFoundError, ProcessLookupError, PermissionError):
        return None


def write(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=2) + '\n')
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run', type=Path, required=True)
    parser.add_argument('--old-pid', type=int, required=True)
    parser.add_argument('--old-group', type=int, required=True)
    parser.add_argument('--checkpoint-step', type=int, default=10000)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    root = args.run.resolve()
    lock = (root / 'batch_switch.lock').open('w')
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    original = process(args.old_pid)
    assert original and original['group'] == args.old_group
    assert 'lerobot.grad_project.training.train_five_block_baseline' in original['command']
    assert str(args.run) in original['command']
    assert original['state'] != 'Z'
    if args.check_only:
        print(json.dumps({'checked_original_process': original, 'target_microbatch': 32}))
        return

    def status(state, **extra):
        value = {'state': state, 'time': time.time(), 'supervisor_pid': os.getpid(),
                 'old_pid': args.old_pid, 'old_group': args.old_group,
                 'target_microbatch': 32, 'checkpoint_step': args.checkpoint_step, **extra}
        write(root / 'batch_switch_status.json', value)
        print(json.dumps(value), flush=True)

    def assert_original():
        current = process(args.old_pid)
        assert current and current['birth'] == original['birth'] and current['state'] != 'Z', 'Original training exited'
        assert current['group'] == args.old_group and current['command'] == original['command']

    stopped = False
    terminated = False
    try:
        status('WAITING_FOR_CHECKPOINT')
        assert_original()
        os.killpg(args.old_group, signal.SIGCONT)
        write(root / 'pause_for_benchmark.json', {'state': 'RESUMED_UNTIL_BATCH_SWITCH',
              'pid': args.old_pid, 'process_group': args.old_group, 'time': time.time()})
        optimizer = root / 'train/latest_optimizer.pt'
        while not optimizer.exists():
            assert_original()
            time.sleep(1)
        assert_original()
        os.killpg(args.old_group, signal.SIGSTOP)
        stopped = True
        status('VALIDATING_CHECKPOINT')
        import torch
        from safetensors import safe_open
        torch.set_num_threads(2)
        recovery = torch.load(optimizer, map_location='cpu', weights_only=False)
        assert recovery['step'] == args.checkpoint_step, recovery['step']
        checkpoint = Path(recovery['checkpoint'])
        assert checkpoint.resolve() == root / f'train/checkpoints/{args.checkpoint_step:06d}/pretrained_model'
        assert recovery['optimizer']['state'] and recovery['optimizer']['param_groups']
        optimizer_steps = {int(s['step']) for s in recovery['optimizer']['state'].values()}
        assert optimizer_steps == {args.checkpoint_step}, optimizer_steps
        assert recovery['torch_rng'].numel() and recovery['cuda_rng'].numel()
        with safe_open(checkpoint / 'model.safetensors', framework='pt') as weights:
            assert len(weights.keys()) > 100
        for name in ('config.json', 'policy_preprocessor.json', 'policy_postprocessor.json'):
            assert json.loads((checkpoint / name).read_text())
        assert shutil.disk_usage(root).free > 8 * 1024**3
        del recovery
        status('CHECKPOINT_VERIFIED_STOPPING_OLD_RUN', checkpoint=str(checkpoint))
        os.killpg(args.old_group, signal.SIGTERM)
        os.killpg(args.old_group, signal.SIGCONT)
        terminated = True
        for _ in range(60):
            alive = [p for entry in Path('/proc').iterdir() if entry.name.isdigit()
                     and (p := process(int(entry.name))) and p['group'] == args.old_group and p['state'] != 'Z']
            if not alive:
                break
            time.sleep(1)
        else:
            raise RuntimeError('Old process group has not exited; refusing concurrent training')
        failure = root / 'queue_failed.txt'
        if failure.exists():
            failure.rename(root / f'queue_exit_during_planned_switch_{time.time_ns()}.txt')
        snapshot = root / 'source_snapshot_batch32'
        snapshot.mkdir(exist_ok=True)
        paths = [Path('src/lerobot/grad_project/training/train_five_block_baseline.py'), Path(__file__)]
        hashes = {}
        for path in paths:
            shutil.copy2(path, snapshot / path.name)
            hashes[str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()
        write(snapshot / 'sha256.json', hashes)
        with (root / 'train_batch32.log').open('a') as log:
            child = subprocess.Popen(['bash', 'project/scripts/gpu/train_five_block_expert_baseline.sh',
                                      '--resume', '--microbatch', '32'], stdout=log,
                                     stderr=subprocess.STDOUT, start_new_session=True)
        (root / 'queue.pid').write_text(str(child.pid) + '\n')
        status('STARTING_BATCH32', launcher_pid=child.pid)
        for _ in range(300):
            assert child.poll() is None, f'Resume exited with {child.returncode}; see train_batch32.log'
            report = json.loads((root / 'train/status.json').read_text())
            if report.get('microbatch') == 32 and report['step'] > args.checkpoint_step:
                status('ACTIVE_BATCH32', launcher_pid=child.pid, first_update=report)
                return
            time.sleep(1)
        raise RuntimeError('Resume started but no batch32 update within 300s; inspect process before intervening')
    except BaseException:
        if stopped and not terminated:
            assert_original()
            os.killpg(args.old_group, signal.SIGCONT)
        status('ERROR', traceback=traceback.format_exc(), old_run_terminated=terminated)
        raise


if __name__ == '__main__':
    main()
