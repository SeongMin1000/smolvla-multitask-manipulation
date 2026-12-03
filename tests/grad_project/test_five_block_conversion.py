import json

import h5py
import numpy as np
import pytest

from lerobot.grad_project.simulation.convert_five_block_to_lerobot import CAMERAS, ORDER, checked_record


def fixture_file(tmp_path):
    path = tmp_path / 'episode.hdf5'
    record = dict(success=True, order=ORDER, train_end_exclusive=5, frames=7,
                  events=[dict(event='placed', color=c) for c in ORDER], task='slot', final={'slot': True})
    with h5py.File(path, 'w') as f:
        f.attrs['record'] = json.dumps(record)
        f['action'] = np.zeros((7, 7))
        f['state'] = np.zeros((7, 8))
        f['phase'] = np.array(['transport']*5 + ['stability_check']*2, dtype='S32')
        for cam in CAMERAS.values():
            f[f'obs/{cam}'] = np.zeros((7, 2, 2, 3), dtype=np.uint8)
    return path


def test_conversion_trims_only_stability(tmp_path):
    with h5py.File(fixture_file(tmp_path), 'r+') as f:
        assert checked_record(f)[1] == 5
        f['phase'][5] = b'release'
        with pytest.raises(ValueError, match='trim'):
            checked_record(f)


def test_conversion_rejects_failure_and_wrong_order(tmp_path):
    with h5py.File(fixture_file(tmp_path), 'r+') as f:
        record = json.loads(f.attrs['record'])
        record['success'] = False
        f.attrs['record'] = json.dumps(record)
        with pytest.raises(ValueError, match='successful'):
            checked_record(f)
        record['success'] = True
        record['order'] = ORDER[::-1]
        f.attrs['record'] = json.dumps(record)
        with pytest.raises(ValueError, match='fixed order'):
            checked_record(f)


def test_sampled_audit_requires_explicit_opt_in_and_complete_checks():
    from lerobot.grad_project.simulation.verify_five_block_conversion import verification_allows_training
    report = dict(passed=True, episodes=[{}] * 2, task_and_boundary_padding_pass=True,
                  stats_pass=True, smolvla_preprocessor_pass=True,
                  full_numeric_and_video_check=False, verification_mode='sampled_video',
                  full_numeric_check=True, video_metadata_pass=True,
                  sampled_video_check=True, checked_loader_samples=10)
    assert not verification_allows_training(report, 2)
    assert verification_allows_training(report, 2, allow_sampled=True)
    assert not verification_allows_training(report, 3, allow_sampled=True)
    assert not verification_allows_training({**report, 'stats_pass': False}, 2, allow_sampled=True)
    assert not verification_allows_training({**report, 'checked_loader_samples': 5}, 2, allow_sampled=True)
