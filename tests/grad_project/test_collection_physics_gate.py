from types import SimpleNamespace

import numpy as np
import pytest

from lerobot.grad_project.simulation import collect_grid_scenarios as runner


@pytest.mark.parametrize('mode', ['success', 'failure', 'mismatch'])
def test_gate_only_records_successful_matching_trajectory(monkeypatch, tmp_path, mode):
    passes, saved = [], []
    class Env:
        def set_episode_plan(self, plan): pass
        def close(self): pass
    class Collector:
        def __init__(self, env, task, seed, output, render, name):
            passes.append(render)
            self.render = render
            value = int(mode == 'mismatch' and render)
            self.arrays = {k: [np.array([value])] for k in ('action','state','physics')}
        def run(self):
            if mode == 'failure': raise runner.DemoFailure('grasp_failure')
            return {}
        def save(self, success, failure, detail):
            record = dict(success=success, failure=failure, render=self.render)
            saved.append(record)
            return record
    monkeypatch.setattr(runner, 'make_env', lambda *a, **k: Env())
    monkeypatch.setattr(runner, 'Collector', Collector)
    args = SimpleNamespace(physics_gate=True, physics_only=False, image_size=512, config=None, output=tmp_path)
    if mode == 'mismatch':
        with pytest.raises(RuntimeError, match='trajectory mismatch'):
            runner.collect_attempt(args, 'slot', 1, {}, 'test')
        assert passes == [False, True] and not saved[0]['success']
    else:
        result = runner.collect_attempt(args, 'slot', 1, {}, 'test')
        assert passes == ([False, True] if mode == 'success' else [False])
        assert result['success'] == (mode == 'success')
        assert result['render'] == (mode == 'success')
    assert len(saved) == 1
