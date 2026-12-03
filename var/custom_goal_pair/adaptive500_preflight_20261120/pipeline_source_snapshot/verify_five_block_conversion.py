"""Audit raw-to-LeRobot numeric data, all RGB frames, and 50-action loading."""
import argparse
import hashlib
import json
from pathlib import Path

import av
import h5py
import numpy as np
import torch

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.grad_project.simulation.convert_five_block_to_lerobot import CAMERAS


def verify(root):
    manifest = json.loads((root / 'conversion_manifest.json').read_text())
    source = Path(manifest['source'])
    fps = manifest['fps']
    ds = LeRobotDataset(manifest['repo_id'], root=root, video_backend='pyav',
                        delta_timestamps={'action': [i / fps for i in range(50)]})
    assert ds.meta.fps == fps
    reports, samples, start, sample_count = [], [], 0, 0
    raw_columns = {'action': [], 'observation.state': []}
    # Sequential decode once per video (episode videos can be concatenated).
    video_iters = {}
    for ep in manifest['episodes']:
        n, ei = ep['frames'], ep['episode_index']
        with (source / ep['source_file']).open('rb') as stream:
            assert hashlib.file_digest(stream, 'sha256').hexdigest() == ep['sha256']
        with h5py.File(source / ep['source_file']) as f:
            column_data = ds.hf_dataset[start:start+n]
            rounding = {}
            for key, raw_key in [('action', 'action'), ('observation.state', 'state')]:
                raw = f[raw_key][:n]
                converted = np.asarray(column_data[key])
                np.testing.assert_array_equal(converted, raw.astype(np.float32))
                rounding[key] = float(np.max(np.abs(converted.astype(np.float64) - raw)))
                raw_columns[key].append(converted)
            np.testing.assert_array_equal(np.asarray(column_data['episode_index']), np.full(n, ei))
            np.testing.assert_array_equal(np.asarray(column_data['frame_index']), np.arange(n))
            np.testing.assert_allclose(np.asarray(column_data['timestamp']), np.arange(n)/fps, atol=1e-5, rtol=0)
            image_report = {}
            for key, cam in CAMERAS.items():
                path = root / ds.meta.get_video_file_path(ei, key)
                if path not in video_iters:
                    container = av.open(str(path))
                    video_iters[path] = (container, iter(container.decode(video=0)))
                _, frames = video_iters[path]
                maximum, absolute_sum, pixels = 0, 0, 0
                block = f[f'obs/{cam}'].chunks[0]
                for begin in range(0, n, block):
                    originals = f[f'obs/{cam}'][begin:min(begin+block, n)]
                    for raw in originals:
                        rgb = next(frames).to_ndarray(format='rgb24')
                        difference = np.abs(rgb.astype(np.int16) - raw.astype(np.int16))
                        maximum = max(maximum, int(difference.max()))
                        absolute_sum += int(difference.sum())
                        pixels += difference.size
                # CRF0 preserves YUV; RGB conversion introduces small integer rounding.
                assert maximum <= 4, (key, maximum)
                image_report[key] = dict(frames=n, max_pixel_error=maximum, mean_pixel_error=absolute_sum/pixels)
            for local in sorted(set([0, n//2, max(0,n-50), n-2, n-1])):
                sample = ds[start+local]
                assert sample['task'] == ep['prompt']
                indices = np.minimum(np.arange(local, local+50), n-1)
                np.testing.assert_array_equal(sample['action'].numpy(), f['action'][:n][indices].astype(np.float32))
                np.testing.assert_array_equal(sample['action_is_pad'].numpy(), np.arange(local,local+50)>=n)
                for key, cam in CAMERAS.items():
                    rgb = sample[key].permute(1,2,0).numpy()*255
                    assert np.max(np.abs(rgb-f[f'obs/{cam}'][local])) <= 4.001
                sample_count += 1
                if not samples:
                    samples = [sample, sample]
                else:
                    samples[-1] = sample
            reports.append(dict(episode=ei, source_file=ep['source_file'], frames=n,
                                numeric_float32_rounding_max=rounding, images=image_report))
            print(f'Checked all values and video frames: {ep["source_file"]}', flush=True)
        start += n
    assert len(ds) == start
    for container, frames in video_iters.values():
        assert next(frames, None) is None, 'Unexpected extra video frames'
        container.close()
    from lerobot.datasets.compute_stats import aggregate_stats, compute_episode_stats
    numeric_features = {k: ds.meta.features[k] for k in raw_columns}
    expected_stats = None
    for index in range(len(manifest['episodes'])):
        episode_stats = compute_episode_stats({k: v[index] for k, v in raw_columns.items()}, numeric_features)
        expected_stats = episode_stats if expected_stats is None else aggregate_stats([expected_stats, episode_stats])
    stats_rounding = {}
    for key, chunks in raw_columns.items():
        values = np.concatenate(chunks).astype(np.float64)
        # Match the library's per-episode float32 accumulation exactly; separately
        # report its precision difference from a direct float64 calculation.
        for stat in ('mean', 'std', 'min', 'max', 'count'):
            np.testing.assert_allclose(ds.meta.stats[key][stat], expected_stats[key][stat], atol=1e-10, rtol=1e-10)
        stats_rounding[key] = {stat: float(np.max(np.abs(ds.meta.stats[key][stat] - getattr(values, stat)(0))))
                               for stat in ('mean', 'std')}
    # Real training processor: tokenization + normalization, with cached tokenizer only.
    from lerobot.configs import FeatureType, PolicyFeature
    from lerobot.policies.smolvla.configuration_smolvla import SmolVLAConfig
    from lerobot.policies.smolvla.processor_smolvla import make_smolvla_pre_post_processors
    config = SmolVLAConfig(device='cpu', push_to_hub=False, input_features={
        'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(8,)),
        **{k: PolicyFeature(type=FeatureType.VISUAL, shape=(3,512,512)) for k in CAMERAS}},
        output_features={'action': PolicyFeature(type=FeatureType.ACTION, shape=(7,))})
    config.validate_features()
    pre, post = make_smolvla_pre_post_processors(config, ds.meta.stats)
    batch = torch.utils.data.default_collate([samples[0], samples[-1]])
    original_actions = batch['action'].clone()
    processed = pre(batch)
    assert processed['action'].shape == (2,50,7)
    assert processed['observation.state'].shape == (2,8)
    assert all(torch.isfinite(v).all() for v in processed.values() if isinstance(v,torch.Tensor))
    torch.testing.assert_close(post(processed['action']), original_actions, atol=1e-6, rtol=1e-5)
    result = dict(passed=True, episodes=reports, total_frames=start, chunk_size=50, fps=fps,
        checked_loader_samples=sample_count, full_numeric_and_video_check=True,
        task_and_boundary_padding_pass=True, stats_pass=True, stats_float64_reference_difference=stats_rounding,
        smolvla_preprocessor_pass=True, processed_shapes={k:list(v.shape) for k,v in processed.items() if isinstance(v,torch.Tensor)},
        model_training_performed=False, upload_performed=False)
    (root / 'conversion_verification.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result,indent=2),flush=True)
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('root',type=Path)
    verify(p.parse_args().root)
