import json
from types import SimpleNamespace

import h5py
import numpy as np
import pytest

from lerobot.grad_project.simulation import collect_adaptive_scenarios as runner
from lerobot.grad_project.simulation.convert_five_block_to_lerobot import checked_record


def test_retry_preserves_angles_and_labels(monkeypatch):
    rows = [[1, 'Task 1', i+1, color.upper(), f'Z{i+1:02}', '좌', angle]
            for i, (color, angle) in enumerate(zip(['red','yellow','wood','green','blue'], [0,20,45,75,0]))]
    env = SimpleNamespace(half=np.array([.02,.02,.01]), cfg={}, zones=[])
    def resolve(env, rr, seed, mm):
        return dict(rows=rr, micro_mm=mm, layout={r[3].lower(): dict(zone_id=r[4], micro_position=r[5]) for r in rr})
    monkeypatch.setattr(runner, 'resolve_plan', resolve)
    monkeypatch.setattr(runner, 'validate_layout', lambda *a: None)
    first = runner.make_plan(env, rows, 4, 1)
    retry = runner.make_plan(env, rows, 5, 2)
    assert first['micro_mm'] == 2.
    assert .5 <= retry['micro_mm'] <= 2.
    for row in rows:
        a, b = first['layout'][row[3].lower()], retry['layout'][row[3].lower()]
        assert a == b
        assert np.rad2deg(a['yaw']) == pytest.approx(row[6])


@pytest.mark.parametrize('mode', ['failure', 'mismatch'])
def test_failed_or_mismatched_trace_is_not_accepted(monkeypatch, tmp_path, mode):
    passes, saved = [], []
    class Env:
        def set_episode_plan(self, plan): pass
        def close(self): pass
    class Collector:
        def __init__(self, env, task, seed, output, render, **kw):
            passes.append(render)
            self.writer = self.image_file = None
            self.arrays = {k: [int(render)] for k in ('action','state','physics')}
        def run(self):
            if mode == 'failure': raise runner.DemoFailure('failed grasp')
            return {}
        def save(self, success, failure, detail):
            record = dict(success=success, failure=failure, collector_settings={})
            saved.append(record)
            return record
    monkeypatch.setattr(runner, 'make_env', lambda *a, **k: Env())
    monkeypatch.setattr(runner, 'SmoothCollector', Collector)
    args = SimpleNamespace(image_size=512, config=None, output=tmp_path)
    if mode == 'failure':
        record = runner.collect(args, 'slot', dict(seed=1), 'attempt')
        assert not record['success'] and passes == [False]
    else:
        with pytest.raises(RuntimeError, match='mismatch'):
            runner.collect(args, 'slot', dict(seed=1), 'attempt')
        assert passes == [False, True] and not saved


def test_new_motion_records_can_convert_without_trimming_return(tmp_path):
    colors = ['red','yellow','wood','green','blue']
    record = dict(success=True, order=colors, train_end_exclusive=5, frames=7,
        events=[dict(event='placed_and_returned', color=c) for c in colors],
        collector_settings=dict(motion_profile='smooth_fixed_hover_v1'), task='stack', final=dict(stack=True))
    with h5py.File(tmp_path/'raw.hdf5', 'w') as f:
        f.attrs['record'] = json.dumps(record)
        f['action'] = np.zeros((7,7)); f['state'] = np.zeros((7,8))
        f['phase'] = np.array(['return_observe']*5+['stability_check']*2, dtype='S32')
        for cam in runner.CAMERAS:
            f[f'obs/{cam}_image'] = np.zeros((7,2,2,3), dtype=np.uint8)
        assert checked_record(f)[1] == 5
        record['events'].pop()
        f.attrs['record'] = json.dumps(record)
        with pytest.raises(ValueError, match='placements'):
            checked_record(f)


@pytest.mark.parametrize('batch_frames', [1, 15])
def test_streamed_rgb_preserves_pre_action_frames_losslessly(monkeypatch, tmp_path, batch_frames):
    from lerobot.grad_project.simulation import collect_five_block_demos as base
    class Writer:
        def append_data(self, frame): pass
        def close(self): pass
    class Env:
        def __init__(self):
            self.i = 0
            self.sim = SimpleNamespace(get_state=lambda: np.array([self.i], dtype=float))
        def obs(self):
            return {**{cam+'_image': (np.arange(8*8*3).reshape(8,8,3)+self.i).astype(np.uint8)
                       for cam in base.CAMERAS}, 'i':self.i, 'robot0_eef_pos':np.zeros(3)}
        def reset(self): return self.obs()
        def step(self, action):
            self.i += 1
            return self.obs(), 0., False, {}
        def geometry(self): return {}
    monkeypatch.setattr(base.imageio, 'get_writer', lambda *a, **k: Writer())
    monkeypatch.setattr(base, 'state_vector', lambda obs: np.array([obs['i']]))
    env = Env()
    c = base.Collector(env, 'slot', 1, tmp_path, True, name='stream', stream_images=True,
                       stream_batch_frames=batch_frames)
    for _ in range(17): c.step(np.zeros(7))
    c.flush_images()
    c.image_file.close(); c.writer.close()
    with h5py.File(tmp_path/'stream.hdf5') as f:
        for cam in base.CAMERAS:
            ds=f[f'obs/{cam}_image']
            assert ds.compression_opts == 3 and ds.shape == (17,8,8,3)
            for i in range(17):
                expected=(np.arange(8*8*3).reshape(8,8,3)+i).astype(np.uint8)[::-1]
                np.testing.assert_array_equal(ds[i], expected)
    np.testing.assert_array_equal(c.arrays['state'], np.arange(17).reshape(-1,1))
    assert not any(c.images.values())


@pytest.mark.parametrize('fps', [20, 30])
def test_simulator_advances_exact_control_time(fps):
    from lerobot.grad_project.simulation.five_block_goal_pair import make_env, load_config
    from lerobot.grad_project.simulation.panda_smooth_pose_flow import DISCRETE_CONFIG
    cfg = load_config(DISCRETE_CONFIG)
    cfg['control_hz'] = fps
    env = make_env('slot', 0, 32, False, cfg)
    try:
        env.reset()
        start = env.sim.data.time
        for _ in range(6):
            env.step(np.zeros(7))
        assert env.sim.data.time-start == pytest.approx(6/fps, abs=1e-10)
        assert env.robots[0].gripper.speed/env.model_timestep == pytest.approx(5.)
    finally:
        env.close()
