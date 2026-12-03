"""Collect complete five-block episodes from the audited Task1/Task2 CSV scripts.

Writes local HDF5/video/JSON, not yet LeRobot format. No upload or training.
Failed attempts remain auditable; no CSV row is changed or silently skipped.
"""

import argparse
import fcntl
import gc
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np

from lerobot.grad_project.simulation.collect_five_block_demos import CAMERAS, Collector, DemoFailure, write_page
from lerobot.grad_project.simulation.five_block_goal_pair import DEFAULT_CONFIG, make_env
from lerobot.grad_project.simulation.generate_grid_scenarios import DEFAULT_OUTPUT, read_csv, validate
from lerobot.grad_project.simulation.scenario_layout import resolve_plan


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    temp.replace(path)


def file_hash(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def attempt_seed(base, task, episode, attempt):
    return int(base + (0 if task == 'slot' else 1_000_000) + episode * 1000 + attempt)


def collect_attempt(args, task, seed, plan, name):
    """Optional physics gate avoids storing RGB for attempts already known to fail."""
    expected = None
    passes = [False, True] if args.physics_gate else [not args.physics_only]
    for render in passes:
        env = make_env(task, seed, args.image_size, render, args.config, cameras=CAMERAS)
        collector = None
        try:
            env.set_episode_plan(plan)
            extra = {}
            if getattr(args, 'grasp_yaw_degrees', 0.):
                extra = dict(grasp_yaw_degrees=args.grasp_yaw_degrees, grasp_yaw_zones=args.grasp_yaw_zones)
            if getattr(args, 'stack_release_clearance', .001) != .001:
                extra['stack_release_clearance'] = args.stack_release_clearance
            if getattr(args, 'slot_placement_yaw_degrees', 0.):
                extra['slot_placement_yaw_degrees'] = args.slot_placement_yaw_degrees
            collector = Collector(env, task, seed, args.output, render, name=name, **extra)
            success, failure, detail, abort = False, None, {}, None
            try:
                detail = collector.run()
                success = True
                if expected is not None:
                    for key, values in expected.items():
                        if not np.array_equal(np.asarray(collector.arrays[key]), values):
                            raise RuntimeError(f'Physics gate / rendered trajectory mismatch: {key}')
            except DemoFailure as error:
                success, failure = False, str(error)
            except BaseException as error:
                success, failure, abort = False, f'aborted_{type(error).__name__}: {error}', error
            if args.physics_gate and not render and success:
                expected = {k: np.asarray(collector.arrays[k]) for k in ('action', 'state', 'physics')}
                print(f'[physics gate passed] {name}; recording identical trajectory with RGB', flush=True)
                continue
            record = collector.save(success, failure, detail)
            if abort is not None:
                raise abort
            return record
        finally:
            env.close()
            del collector
            gc.collect()
    raise RuntimeError('No completed collection pass')


def refresh(output, records, physics_only, blocked):
    save_json(output / 'summary.json', records)
    accepted = [r['file'] for r in records if r['success'] and not physics_only]
    save_json(output / 'accepted.json', accepted)
    successful = {(r['task'], r['episode_plan']['episode']) for r in records if r['success']}
    missing = {t: [e for e in range(1, 139) if (t, e) not in successful] for t in ('slot', 'stack')}
    status = dict(full_276_successful=not any(missing.values()), physics_only=physics_only,
                  accepted_count=len(accepted), attempts=len(records),
                  successful_counts={t: 138 - len(missing[t]) for t in missing},
                  missing_episodes=missing, preflight_blocked=blocked)
    save_json(output / 'progress.json', status)
    write_page(output, records)
    return status


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scenario-dir', type=Path, default=DEFAULT_OUTPUT)
    p.add_argument('--config', type=Path, default=DEFAULT_CONFIG)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--episodes', nargs='+', type=int, help='Default: all 138 episode IDs')
    p.add_argument('--tasks', nargs='+', choices=['slot', 'stack'], default=['slot', 'stack'])
    p.add_argument('--image-size', type=int, default=512)
    p.add_argument('--micro-mm', type=float, default=2.)
    p.add_argument('--seed', type=int, default=20261117)
    p.add_argument('--max-attempts', type=int, default=3, help='Total per EP, including previous attempts on resume')
    p.add_argument('--physics-only', action='store_true')
    p.add_argument('--physics-gate', action='store_true', help='Screen without RGB; record only successful physical attempts')
    p.add_argument('--grasp-yaw-degrees', type=float, default=0., choices=[0., 90., -90., 180.])
    p.add_argument('--grasp-yaw-zones', nargs='+', default=['Z01', 'Z02'])
    p.add_argument('--stack-release-clearance', type=float, default=.001)
    p.add_argument('--slot-placement-yaw-degrees', type=float, default=0., choices=[0., 90., -90., 180.],
                   help='Square-block placement yaw, only in grasp-yaw-zones and only for slot task')
    p.add_argument('--missing-from', type=Path, help='Collect only scenarios lacking accepted RGB in this parent run')
    p.add_argument('--min-free-gb', type=float, default=20., help='Stop before an attempt if disk space is low')
    p.add_argument('--plan-only', action='store_true', help='Audit all 276 spawn plans, do not step the collector')
    p.add_argument('--resume', action='store_true')
    args = p.parse_args()
    if args.physics_gate and args.physics_only:
        p.error('physics-gate already includes physics screening followed by RGB')
    if not 0 < args.stack_release_clearance <= .02:
        p.error('Stack release clearance must be in (0, .02] metres')
    if args.max_attempts < 1 or args.image_size < 1 or args.micro_mm <= 0:
        p.error('Positive max-attempts, image-size and micro-mm required')
    episodes = sorted(set(args.episodes or range(1, 139)))
    if not all(1 <= e <= 138 for e in episodes):
        p.error('Episode IDs must be 1..138')
    paths = [args.scenario_dir / f'Task{i}_138ep_Scenario.csv' for i in (1, 2)]
    tasks = [read_csv(path) for path in paths]
    validate(tasks, [f'Z{i:02}' for i in range(1, 47)])
    grid = json.loads((args.scenario_dir / 'grid_snapshot.json').read_text())
    cfg = json.loads(args.config.read_text())
    parent_successful = set()
    parent_manifest = None
    if args.missing_from:
        parent = args.missing_from
        pp = json.loads((parent / 'protocol.json').read_text())
        accepted = json.loads((parent / 'accepted.json').read_text())
        records = json.loads((parent / 'summary.json').read_text())
        if pp['physics_only'] or json.loads((parent / 'scene_config.json').read_text()) != cfg:
            p.error('Recovery requires rendered parent with identical scene config')
        if pp['csv_sha256'] != [file_hash(path) for path in paths] or pp['micro_mm'] != args.micro_mm:
            p.error('Recovery CSV/micro settings must match parent')
        if pp['image_size'] != args.image_size:
            p.error('Recovery image size must match parent')
        parent_successful = {(r['task'], r['episode_plan']['episode']) for r in records
                             if r['file'] in accepted and r['success'] and r['video']}
        if len(parent_successful) != len(accepted):
            p.error('Parent has duplicate or invalid accepted episodes')
        parent_manifest = dict(path=str(parent.resolve()), accepted_count=len(accepted),
                               accepted_sha256=file_hash(parent / 'accepted.json'),
                               summary_sha256=file_hash(parent / 'summary.json'))
    if cfg.get('show_zone_overlay') or cfg.get('distractor_count') or cfg.get('spawn_mode') != 'grid':
        p.error('Need grid mode, no distractors and no debug overlay')
    sources = [Path(__file__), *[Path(__file__).with_name(n) for n in
                ['scenario_layout.py', 'five_block_goal_pair.py', 'collect_five_block_demos.py',
                 'collect_custom_goal_pair.py', 'grid_zones.py', 'grid_zone_overlay.py', 'block_angles.py']]]
    from importlib.metadata import version
    protocol = dict(generator='CSV scripted physics expert; no learned policy; no post-reset state forcing',
                    scenario_mode=True, fps=20, cameras=list(CAMERAS), image_size=args.image_size,
                    image_transform='vertical flip', physics_only=args.physics_only,
                    physics_gate=args.physics_gate,
                    grasp_yaw_degrees=args.grasp_yaw_degrees, grasp_yaw_zones=args.grasp_yaw_zones,
                    stack_release_clearance=args.stack_release_clearance, recovery_parent=parent_manifest,
                    slot_placement_yaw_degrees=args.slot_placement_yaw_degrees,
                    micro_mm=args.micro_mm, micro_camera='agentview', seed=args.seed,
                    state='eef xyz + axisangle + two gripper joints', action='relative OSC pose6 + gripper; +1 close',
                    acceptance='five placements in CSV order;5s stable <=2mm;final retreat>=10cm',
                    config_sha256=file_hash(args.config), csv_sha256=[file_hash(path) for path in paths],
                    grid_sha256=file_hash(args.scenario_dir / 'grid_snapshot.json'),
                    source_sha256={str(path.name): file_hash(path) for path in sources},
                    versions={n: version(n) for n in ['robosuite', 'mujoco', 'h5py']})
    if args.resume:
        if not args.output.is_dir() or json.loads((args.output / 'protocol.json').read_text()) != protocol:
            p.error('Resume requires identical inputs, source, seed, rendering and micro settings')
    else:
        args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / '.collection.lock').open('w') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not args.resume:
            save_json(args.output / 'protocol.json', protocol)
            save_json(args.output / 'scene_config.json', cfg)
            for path in paths:
                (args.output / path.name).write_bytes(path.read_bytes())
            save_json(args.output / 'scenario_grid.json', grid)
            snapshot = args.output / 'source_snapshot'
            snapshot.mkdir()
            for path in sources:
                shutil.copy2(path, snapshot / path.name)
        # Individual records recover attempts saved just before an interrupted summary write.
        records = [json.loads(path.read_text()) for path in sorted(args.output.glob('*_ep*_attempt*.json'))]
        successful = {(r['task'], r['episode_plan']['episode']) for r in records if r['success']}
        blocked, preflight = [], []
        for task_index, task in enumerate(('slot', 'stack')):
            env = make_env(task, args.seed, args.image_size, False, args.config, cameras=CAMERAS)
            try:
                # Require exact ID/coordinate/size correspondence with the CSV's frozen grid.
                actual = json.loads(json.dumps(env.zone_report['zones']))
                if actual != grid['zones']:
                    raise RuntimeError('Live grid differs from scenario grid; refuse reassigned Zone IDs')
                save_json(args.output / 'grid_report.json', env.zone_report)
                for episode in range(1, 139):
                    rows = tasks[task_index][(episode - 1) * 5:episode * 5]
                    try:
                        plan = resolve_plan(env, rows, attempt_seed(args.seed, task, episode, 1), args.micro_mm)
                        preflight.append(dict(task=task, episode=episode, valid=True, plan=plan))
                    except ValueError as error:
                        item = dict(task=task, episode=episode, reason=str(error))
                        blocked.append(item)
                        preflight.append(dict(**item, valid=False))
                        print(f'[blocked] {task} EP{episode}: {error}', flush=True)
                        continue
                    if (args.plan_only or task not in args.tasks or episode not in episodes
                            or (task, episode) in successful or (task, episode) in parent_successful):
                        continue
                    prefix = f'{task}_ep{episode:04d}_attempt'
                    # Partial HDF5/video files also consume their attempt number; never overwrite.
                    existing = [int(path.stem.split('_attempt')[-1]) for path in args.output.glob(prefix + '*.*')
                                if path.stem.split('_attempt')[-1].isdigit()]
                    first = max(existing, default=0) + 1
                    for attempt in range(first, args.max_attempts + 1):
                        if shutil.disk_usage(args.output).free < args.min_free_gb * 1024**3:
                            save_json(args.output / 'STORAGE_STOP.json', dict(min_free_gb=args.min_free_gb))
                            raise RuntimeError('Disk-space reserve reached; collection stopped without deleting data')
                        seed = attempt_seed(args.seed, task, episode, attempt)
                        plan = resolve_plan(env, rows, seed, args.micro_mm)
                        name = prefix + f'{attempt:02d}'
                        record = collect_attempt(args, task, seed, plan, name)
                        success, failure = record['success'], record['failure']
                        records.append(record)
                        refresh(args.output, records, args.physics_only, blocked)
                        print(json.dumps(dict(name=name, success=success, failure=failure), ensure_ascii=False), flush=True)
                        gc.collect()
                        if success:
                            successful.add((task, episode))
                            break
            finally:
                env.close()
            save_json(args.output / 'preflight.json', preflight)
        status = refresh(args.output, records, args.physics_only, blocked)
        selected_missing = [(t, e) for t in args.tasks for e in episodes
                            if (t, e) not in successful and (t, e) not in parent_successful]
        status['selected_missing'] = selected_missing
        status['selected_complete'] = not args.plan_only and not selected_missing
        save_json(args.output / 'progress.json', status)
        if status['full_276_successful'] and not args.physics_only:
            (args.output / 'COMPLETE').write_text('All 276 CSV episodes accepted with images.\n')
        print(json.dumps(dict(output=str(args.output), selected_complete=status['selected_complete'],
                              successful_counts=status['successful_counts'],
                              preflight_blocked=len(blocked), missing_selected_count=len(selected_missing)), ensure_ascii=False), flush=True)
        if not args.plan_only and not status['selected_complete']:
            raise SystemExit(2)


if __name__ == '__main__':
    main()
