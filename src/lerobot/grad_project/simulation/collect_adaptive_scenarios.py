"""Collect 250+250 audited, four-angle, smooth five-block expert demonstrations.

Stream RGB to disk, screen with identical physics first, and retry missing EPs.
Nothing is uploaded, and failed attempts never enter accepted.json.
"""
import argparse
import csv
import fcntl
import gc
import json
import shutil
import time
from importlib.metadata import version
from pathlib import Path

import h5py
import numpy as np

from lerobot.grad_project.simulation.collect_five_block_demos import CAMERAS, DemoFailure, write_page
from lerobot.grad_project.simulation.collect_grid_scenarios import attempt_seed, file_hash, save_json
from lerobot.grad_project.simulation.five_block_goal_pair import make_env
from lerobot.grad_project.simulation.panda_smooth_pose_flow import DISCRETE_CONFIG, SmoothCollector
from lerobot.grad_project.simulation.scenario_layout import resolve_plan, validate_layout


def read_scenario(path):
    with path.open(encoding='utf-8-sig', newline='') as f:
        reader = csv.reader(f)
        header = next(reader)
        if len(header) != 7:
            raise ValueError('Expected six scenario columns plus explicit block angle')
        rows = [[int(r[0]), r[1], int(r[2]), r[3], r[4], r[5], int(r[6])] for r in reader]
    if len(rows) != 1250:
        raise ValueError('Expected 250 full five-block episodes')
    for ep in range(1, 251):
        group = rows[(ep-1)*5:ep*5]
        if ([r[0] for r in group] != [ep]*5 or [r[2] for r in group] != [1, 2, 3, 4, 5]
                or [r[3] for r in group] != ['RED', 'YELLOW', 'WOOD', 'GREEN', 'BLUE']
                or len({r[4] for r in group}) != 5
                or any(r[6] not in (0, 20, 45, 75) for r in group)):
            raise ValueError(f'Invalid scenario episode {ep}')
    return rows


def make_plan(env, rows, seed, attempt):
    # First attempt exactly follows the CSV 2mm micro offset. On retry vary only
    # its magnitude (0.5..2mm); preserve zone, direction, angle, order and task.
    magnitude = 2. if attempt == 1 else float(np.random.default_rng(seed).uniform(.5, 2.))
    plan = resolve_plan(env, [r[:6] for r in rows], seed, magnitude)
    for row in rows:
        entry = plan['layout'][row[3].lower()]
        yaw = float(np.deg2rad(row[6]))
        c, s = abs(np.cos(yaw)), abs(np.sin(yaw))
        entry.update(yaw=yaw, extent=(np.array([[c, s], [s, c]]) @ env.half[:2]).tolist())
    validate_layout(env.cfg, env.zones, plan['layout'])
    plan.update(rows=rows, attempt=attempt, angle_source='explicit CSV degrees')
    return plan


def audit_raw(path, image_size):
    with h5py.File(path, 'r') as f:
        record = json.loads(f.attrs['record'])
        n = len(f['action'])
        if not record['success'] or n != record['frames'] or not 0 < record['train_end_exclusive'] <= n:
            raise RuntimeError('Incomplete successful episode')
        for key in ('action', 'state', 'physics', 'phase', 'color'):
            if len(f[key]) != n:
                raise RuntimeError(f'Length mismatch: {key}')
        for key in ('action', 'state', 'physics'):
            if not np.isfinite(f[key][:]).all():
                raise RuntimeError(f'Nonfinite {key}')
        hz = record.get('fps', 20)
        if not np.allclose(np.diff(f['physics'][:, 0]), 1/hz, atol=1e-8, rtol=0):
            raise RuntimeError('Actual physics time does not match recorded FPS')
        if f['action'].shape[1] != 7 or np.abs(f['action'][:]).max() > 1.:
            raise RuntimeError('Invalid OSC action')
        for cam in CAMERAS:
            ds = f[f'obs/{cam}_image']
            if ds.shape != (n, image_size, image_size, 3) or ds.dtype != np.uint8:
                raise RuntimeError(f'Invalid RGB dataset: {cam}: {ds.shape}')
            for i in (0, n//2, n-1):
                if ds[i].std() < 1.:
                    raise RuntimeError(f'Blank image: {cam} frame{i}')
        if len([e for e in record['events'] if e['event'] == 'placed_and_returned']) != 5:
            raise RuntimeError('Missing full five placements/returns')
    return dict(frames=n, image_size=image_size, checked=True)


def collect(args, task, plan, name):
    expected = None
    for render in (False, True):
        env = make_env(task, plan['seed'], args.image_size, render, args.config, cameras=CAMERAS)
        c = None
        try:
            env.set_episode_plan(plan)
            c = SmoothCollector(env, task, plan['seed'], args.output, render, name=name,
                                orientation_mode='adaptive', stream_images=render, stream_batch_frames=15)
            success, failure, detail = False, None, {}
            try:
                detail = c.run()
                success = True
            except DemoFailure as error:
                failure = str(error)
            if not render and success:
                expected = {k: np.asarray(c.arrays[k]) for k in ('action', 'state', 'physics')}
                print(f'[physics passed] {name}; writing two-camera RGB', flush=True)
                continue
            if render:
                if not success or any(not np.array_equal(np.asarray(c.arrays[k]), values)
                                      for k, values in expected.items()):
                    raise RuntimeError(f'Physics/RGB trajectory mismatch: {name}')
            record = c.save(success, failure, detail)
            record['collector_settings'].update(orientation_mode='adaptive', motion_profile='smooth_fixed_hover_v1')
            if success:
                with h5py.File(args.output / record['file'], 'r+') as f:
                    f.attrs['record'] = json.dumps(record)
                record['raw_audit'] = audit_raw(args.output / record['file'], args.image_size)
                if not (args.output / record['video']).is_file():
                    raise RuntimeError('Missing video')
            save_json(args.output / f'{name}.json', record)
            return record
        finally:
            if c is not None:
                if c.writer is not None:
                    c.writer.close()
                if c.image_file is not None:
                    if c.image_file.id.valid:
                        c.flush_images()
                    c.image_file.close()
            env.close()
            del c
            gc.collect()
    raise RuntimeError('Collection returned no record')


def refresh(args, records, state, current=None):
    accepted = [r for r in records if r['success'] and r.get('raw_audit', {}).get('checked')]
    keys = [(r['task'], r['episode_plan']['episode']) for r in accepted]
    if len(keys) != len(set(keys)):
        raise RuntimeError('Duplicate accepted scenario')
    missing = {t: [e for e in range(1, 251) if (t, e) not in keys] for t in ('slot', 'stack')}
    status = dict(state=state, current=current, updated=time.strftime('%Y-%m-%d %H:%M:%S'),
                  target_per_task=250, successful_counts={t: 250-len(missing[t]) for t in missing},
                  accepted_count=len(accepted), attempts=len(records), missing_episodes=missing,
                  free_gib=round(shutil.disk_usage(args.output).free / 1024**3, 2))
    save_json(args.output / 'summary.json', records)
    save_json(args.output / 'accepted.json', [r['file'] for r in accepted])
    save_json(args.output / 'progress.json', status)
    write_page(args.output, records)
    return set(keys)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario-dir', type=Path, default=Path('var/custom_goal_pair/scenarios_adaptive_250ep'))
    p.add_argument('--config', type=Path, default=DISCRETE_CONFIG.with_name('five_block_goal_pair_30hz.json'))
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--image-size', type=int, default=512)
    p.add_argument('--chunk-size', type=int, choices=[50], default=50,
                   help='Downstream SmolVLA contract; collection stores individual30Hz actions')
    p.add_argument('--seed', type=int, default=20261120)
    p.add_argument('--max-attempts', type=int, default=20)
    p.add_argument('--min-free-gb', type=float, default=30.)
    p.add_argument('--limit-successes', type=int, help='Smoke test stop after this total; resume later without limit')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.max_attempts < 1 or args.image_size < 16 or args.min_free_gb < 1:
        p.error('Invalid attempts/image size/disk reserve')
    paths = [args.scenario_dir / f'Task{i}_250ep_Scenario.csv' for i in (1, 2)]
    tasks = dict(zip(('slot', 'stack'), [read_scenario(path) for path in paths], strict=True))
    grid = json.loads((args.scenario_dir / 'grid_snapshot.json').read_text())
    cfg = json.loads(args.config.read_text())
    if cfg.get('show_zone_overlay') or cfg.get('distractor_count') or cfg['spawn_mode'] != 'grid':
        raise ValueError('Need clean grid scenario environment')
    sources = [Path(__file__), *[Path(__file__).with_name(n) for n in (
        'panda_smooth_pose_flow.py', 'scenario_layout.py', 'five_block_goal_pair.py',
        'collect_five_block_demos.py', 'collect_custom_goal_pair.py', 'grid_zones.py',
        'grid_zone_overlay.py', 'block_angles.py', 'collect_grid_scenarios.py')]]
    protocol = dict(generator='scripted OSC physics expert; no policy, no post-reset object forcing',
        episodes_per_task=250, fps=cfg.get('control_hz', 20), image_size=args.image_size, cameras=list(CAMERAS),
        image_transform='vertical flip', rgb_storage='HDF5 gzip3 lossless15-frame32x32tiles',
        policy_contract=dict(chunk_size=args.chunk_size, n_action_steps=50, execution_hz=cfg.get('control_hz', 20)),
        seed=args.seed, physics_only=False, physics_gate=True,
        orientation_mode='adaptive', motion_profile='smooth_fixed_hover_v1',
        retries='same CSV zone/order/angle/micro direction; offset magnitude 0.5..2mm; first attempt2mm',
        action='relative OSC pose6 + gripper; +1 close', state='eef xyz + axisangle + two gripper joints',
        acceptance='five placements and returns;5s stable <=2mm;final retreat>=10cm;RGB physics trace identical',
        config_sha256=file_hash(args.config), csv_sha256=[file_hash(path) for path in paths],
        grid_sha256=file_hash(args.scenario_dir / 'grid_snapshot.json'),
        source_sha256={path.name: file_hash(path) for path in sources},
        versions={n: version(n) for n in ('robosuite', 'mujoco', 'h5py')})
    if args.resume:
        if json.loads((args.output / 'protocol.json').read_text()) != protocol:
            raise RuntimeError('Resume source/config/scenario differs; refusing mixed dataset')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / '.collection.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            save_json(args.output / 'protocol.json', protocol)
            save_json(args.output / 'scene_config.json', cfg)
            save_json(args.output / 'policy_contract.json', protocol['policy_contract'])
            save_json(args.output / 'scenario_grid.json', grid)
            for path in paths:
                shutil.copy2(path, args.output / path.name)
            snapshot = args.output / 'source_snapshot'
            snapshot.mkdir()
            for path in sources:
                shutil.copy2(path, snapshot / path.name)
        records = [json.loads(path.read_text()) for path in sorted(args.output.glob('*_ep*_attempt*.json'))]
        for r in records:
            if r['success']:
                r['raw_audit'] = audit_raw(args.output / r['file'], args.image_size)
        accepted = refresh(args, records, 'preflight')
        envs = {}
        try:
            preflight = []
            for task in tasks:
                env = make_env(task, args.seed, args.image_size, False, args.config, cameras=CAMERAS)
                envs[task] = env
                if json.loads(json.dumps(env.zone_report['zones'])) != grid['zones']:
                    raise RuntimeError('Frozen scenario/live grid mismatch')
                for ep in range(1, 251):
                    plan = make_plan(env, tasks[task][(ep-1)*5:ep*5], attempt_seed(args.seed, task, ep, 1), 1)
                    preflight.append(plan)
            save_json(args.output / 'preflight.json', preflight)
            print('[preflight passed] all500 layouts;75mm spacing; four angles', flush=True)
            while len(accepted) < 500:
                attempted = False
                for ep in range(1, 251):
                    for task in tasks:
                        if (task, ep) in accepted:
                            continue
                        if args.limit_successes and len(accepted) >= args.limit_successes:
                            refresh(args, records, 'smoke_complete')
                            return
                        prefix = f'{task}_ep{ep:04d}_attempt'
                        existing = [int(f.stem.split('_attempt')[-1]) for f in args.output.glob(prefix+'*.*')
                                    if f.stem.split('_attempt')[-1].isdigit()]
                        attempt = max(existing, default=0)+1
                        if attempt > args.max_attempts:
                            continue
                        if shutil.disk_usage(args.output).free < args.min_free_gb*1024**3:
                            raise RuntimeError('Storage reserve reached; data preserved')
                        plan = make_plan(envs[task], tasks[task][(ep-1)*5:ep*5],
                                         attempt_seed(args.seed, task, ep, attempt), attempt)
                        name = prefix+f'{attempt:03d}'
                        refresh(args, records, 'collecting', name)
                        start = time.monotonic()
                        record = collect(args, task, plan, name)
                        record['wall_seconds'] = round(time.monotonic()-start, 2)
                        save_json(args.output / f'{name}.json', record)
                        records.append(record)
                        accepted = refresh(args, records, 'collecting')
                        attempted = True
                        print(json.dumps(dict(name=name, success=record['success'], failure=record['failure'],
                                              accepted=len(accepted), seconds=record['wall_seconds'])), flush=True)
                if not attempted:
                    raise RuntimeError('Retry limit reached for remaining EPs; see progress.json; no failures accepted')
            refresh(args, records, 'complete')
        except BaseException as error:
            refresh(args, records, 'stopped', f'{type(error).__name__}: {error}')
            raise
        finally:
            for env in envs.values():
                env.close()


if __name__ == '__main__':
    main()
