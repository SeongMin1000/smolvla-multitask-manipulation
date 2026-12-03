"""Convert accepted five-block HDF5 demonstrations locally; never upload.

Observations precede their paired actions. Camera1=external agentview,
camera2=wrist; HDF5 RGB is already upright. Only the final stability-check
suffix is omitted. Actions remain normalized relative OSC, NOT joint angles.
"""
import argparse
import hashlib
import json
from pathlib import Path

import h5py
import numpy as np

CAMERAS = {'observation.images.camera1': 'agentview_image',
           'observation.images.camera2': 'robot0_eye_in_hand_image'}
ORDER = ['red', 'yellow', 'wood', 'green', 'blue']


def checked_record(f):
    record = json.loads(f.attrs['record'])
    n = int(record['train_end_exclusive'])
    if not record['success'] or record['order'] != ORDER or not 0 < n < len(f['action']):
        raise ValueError('Need successful full episode with current fixed order and stability suffix')
    smooth = record.get('collector_settings', {}).get('motion_profile') == 'smooth_fixed_hover_v1'
    placement_event = 'placed_and_returned' if smooth else 'placed'
    placed = [e['color'] for e in record['events'] if e['event'] == placement_event]
    if placed != ORDER or not record['final'][record['task']]:
        raise ValueError('Five placements / final goal not verified')
    if not all(p.decode() == 'stability_check' for p in f['phase'][n:]):
        raise ValueError('Refuse to trim anything except stability check')
    for key, width in [('action', 7), ('state', 8)]:
        a = f[key][:]
        if a.shape != (record['frames'], width) or not np.isfinite(a).all():
            raise ValueError(f'Invalid {key}')
        if key == 'action' and np.max(np.abs(a)) > 1:
            raise ValueError('Action outside normalized OSC range')
    for cam in CAMERAS.values():
        if f[f'obs/{cam}'].shape[0] != record['frames'] or f[f'obs/{cam}'].dtype != np.uint8:
            raise ValueError('Camera length mismatch')
    return record, n


def convert(source, output, repo_id):
    from lerobot.configs.video import VideoEncoderConfig
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    protocol = json.loads((source / 'protocol.json').read_text())
    accepted = json.loads((source / 'accepted.json').read_text())
    fps = protocol['fps']
    if not accepted or protocol['physics_only'] or fps not in (20, 30):
        raise ValueError('Need rendered accepted demonstrations at20or30Hz')
    if len(set(accepted)) != len(accepted):
        raise ValueError('Duplicate accepted files')
    expected_config = json.loads((source / 'scene_config.json').read_text())
    records = []
    # Preflight all files before creating output.
    for name in accepted:
        if Path(name).name != name:
            raise ValueError('Expected local HDF5 basename')
        with h5py.File(source / name) as f:
            record, n = checked_record(f)
            if record.get('fps', 20) != fps:
                raise ValueError('Episode FPS does not match dataset protocol')
            if json.loads(f.attrs['config']) != expected_config:
                raise ValueError('Mixed scene configurations')
            for cam in CAMERAS.values():
                if f[f'obs/{cam}'].shape[1:] != (protocol['image_size'], protocol['image_size'], 3):
                    raise ValueError('Image shape mismatch')
            records.append((name, record, n))
    features = {
        'observation.state': {'dtype': 'float32', 'shape': (8,), 'names':
            ['eef_x_m', 'eef_y_m', 'eef_z_m', 'axisangle_x_rad', 'axisangle_y_rad',
             'axisangle_z_rad', 'gripper_joint_left_m', 'gripper_joint_right_m']},
        'action': {'dtype': 'float32', 'shape': (7,), 'names':
            ['osc_dx', 'osc_dy', 'osc_dz', 'osc_rx', 'osc_ry', 'osc_rz', 'gripper_close_positive']},
    }
    for key in CAMERAS:
        features[key] = {'dtype': 'video', 'shape': (protocol['image_size'], protocol['image_size'], 3),
                         'names': ['height', 'width', 'channels']}
    dataset = LeRobotDataset.create(repo_id, fps=fps, root=output, features=features,
        robot_type='panda_osc_pose', streaming_encoding=True, encoder_threads=2,
        camera_encoder=VideoEncoderConfig(vcodec='h264', pix_fmt='yuv444p', crf=0, preset='fast'),
        video_backend='pyav')
    provenance = []
    try:
        for episode_index, (name, record, n) in enumerate(records):
            with h5py.File(source / name) as f:
                states, actions = f['state'][:n].astype(np.float32), f['action'][:n].astype(np.float32)
                block = f[f'obs/{next(iter(CAMERAS.values()))}'].chunks[0]
                for begin in range(0, n, block):
                    stop = min(begin + block, n)
                    images = {key: f[f'obs/{cam}'][begin:stop] for key, cam in CAMERAS.items()}
                    for i in range(begin, stop):
                        frame = {'observation.state': states[i], 'action': actions[i], 'task': record['prompt']}
                        frame.update({key: value[i-begin] for key, value in images.items()})
                        dataset.add_frame(frame)
                dataset.save_episode()
            with (source / name).open('rb') as stream:
                digest = hashlib.file_digest(stream, 'sha256').hexdigest()
            provenance.append(dict(episode_index=episode_index, source_file=name, sha256=digest,
                frames=n, original_frames=record['frames'], task=record['task'],
                scenario_episode=record['episode_plan']['episode'], prompt=record['prompt'],
                collector_settings=record.get('collector_settings', dict(
                    grasp_yaw_degrees=0., grasp_yaw_zones=[], stack_release_clearance=.001))))
            print(f'Converted {name}: {n} frames', flush=True)
    finally:
        dataset.finalize()
    manifest = dict(source=str(source.resolve()), repo_id=repo_id, episodes=provenance,
        camera_mapping=CAMERAS, fps=fps, action_semantics=protocol['action'],
        trim='only final stability_check suffix', image_encoding='H264 CRF0 YUV444; RGB conversion may round pixels',
        raw_preserved=True, protocol=protocol, scene_config=expected_config)
    (output / 'conversion_manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    (output / 'README.md').write_text(
        '# Five-block slot / stack demonstrations\n\n'
        'Synthetic scripted demonstrations in the custom Panda simulation; no learned policy.\n\n'
        f'- {len(provenance)} successful full episodes, '
        f'{sum(e["frames"] for e in provenance)} frames at {fps} Hz.\n'
        '- Fixed red, yellow, wood, green, blue order. Failed attempts are excluded.\n'
        '- camera1: external agentview; camera2: wrist; upright RGB, no extra flip.\n'
        '- State8: end-effector xyz (metres), axis-angle (radians), two gripper joints (metres).\n'
        '- Action7: normalized relative OSC pose6 plus gripper (+1 close, -1 open).\n'
        f'- Replay with the same Panda OSC controller and {fps} Hz environment. These are not SO-101 joint commands.\n'
        '- Final 5-second stability-check suffix is omitted; placement and retreat are retained.\n'
        '- H264 CRF0 YUV444: RGB/YUV conversion may round pixel values. Original HDF5 is retained.\n'
        f'- Minimum spawn center distance: {expected_config.get("spawn_min_center_distance", 0) * 1000:g} mm.\n'
        '- No train/validation split assigned yet.\n'
        '- See conversion_manifest.json for per-episode provenance and scene configuration.\n'
        '- Conversion checks are complete only when conversion_verification.json reports passed.\n'
    )
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--repo-id', default='local/five_block_conversion_smoke')
    args = p.parse_args()
    convert(args.source, args.output, args.repo_id)


if __name__ == '__main__':
    main()
