"""Block partition and projection tests, including globally hidden conflicts."""

import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'project/scripts/train'))
from smolvla_module_pcgrad import compute_module_pcgrad, parameter_module_groups
from train_smolvla_same_color_pcgrad import compute_pcgrad


class TestModulePCGrad(unittest.TestCase):
    def test_hidden_block_conflict(self):
        g1 = [torch.tensor([1., 0.]), torch.tensor([10., 0.])]
        g2 = [torch.tensor([-1., 1.]), torch.tensor([10., 0.])]
        self.assertFalse(compute_pcgrad(g1, g2)[-1])
        a, b, info = compute_module_pcgrad(g1, g2, {'first': [0], 'second': [1]})
        torch.testing.assert_close(a[0], torch.tensor([.5, .5]))
        torch.testing.assert_close(b[0], torch.tensor([0., 1.]))
        self.assertTrue(torch.equal(a[1], g1[1]))
        self.assertEqual([r['conflict'] for r in info], [True, False])

    def test_one_group_matches_global(self):
        g1 = [torch.tensor([1., 0.]), torch.tensor([0., 1.])]
        g2 = [torch.tensor([-1., 1.]), torch.tensor([0., -1.])]
        a, b, _ = compute_module_pcgrad(g1, g2, {'all': [0, 1]})
        x, y, *_ = compute_pcgrad(g1, g2)
        for actual, expected in zip(a+b, x+y, strict=True):
            self.assertTrue(torch.equal(actual, expected))

    def test_no_conflict_and_zero(self):
        g1 = [torch.zeros(3), torch.tensor([1., 2.])]
        g2 = [torch.ones(3), torch.tensor([2., 3.])]
        a, b, info = compute_module_pcgrad(g1, g2, {'zero': [0], 'positive': [1]})
        self.assertFalse(any(r['conflict'] for r in info))
        for actual, expected in zip(a+b, g1+g2, strict=True):
            self.assertTrue(torch.equal(actual, expected))

    def test_invalid_partitions(self):
        g = [torch.ones(2), torch.ones(2)]
        for groups in [{'missing': [0]}, {'duplicate': [0, 0, 1]}, {'outside': [0, 2]}, {'a': [0, 1], 'empty': []}]:
            with self.subTest(groups=groups), self.assertRaises(ValueError):
                compute_module_pcgrad(g, g, groups)

    def test_module_names(self):
        names = ['model.vlm_with_expert.lm_expert.layers.0.self_attn.q_proj.weight',
                 'model.vlm_with_expert.lm_expert.layers.0.mlp.gate_proj.weight',
                 'model.vlm_with_expert.lm_expert.layers.1.self_attn.q_proj.weight',
                 'model.action_out_proj.weight', 'model.action_out_proj.bias']
        self.assertEqual(parameter_module_groups(names), {'expert_layer_0': [0, 1],
                          'expert_layer_1': [2], 'model.action_out_proj': [3, 4]})
        with self.assertRaises(ValueError):
            parameter_module_groups(['same', 'same'])

    def test_numpy_reference_and_originals_unchanged(self):
        rng = np.random.default_rng(42)
        for _ in range(100):
            x, y = rng.normal(size=(2, 4, 7)).astype(np.float32)
            g1, g2 = [torch.from_numpy(v.copy()) for v in x], [torch.from_numpy(v.copy()) for v in y]
            a, b, _ = compute_module_pcgrad(g1, g2, {'first': [0, 1], 'second': [2, 3]})
            expected_x, expected_y = x.copy(), y.copy()
            for ids in [[0, 1], [2, 3]]:
                xx, yy = x[ids].astype(np.float64), y[ids].astype(np.float64)
                dot = (xx*yy).sum()
                if dot < 0:
                    expected_x[ids] = xx-dot/(yy*yy).sum()*yy
                    expected_y[ids] = yy-dot/(xx*xx).sum()*xx
            np.testing.assert_allclose(torch.stack(a).numpy(), expected_x, atol=5e-7, rtol=5e-6)
            np.testing.assert_allclose(torch.stack(b).numpy(), expected_y, atol=5e-7, rtol=5e-6)
            np.testing.assert_array_equal(torch.stack(g1).numpy(), x)
            np.testing.assert_array_equal(torch.stack(g2).numpy(), y)


if __name__ == '__main__':
    unittest.main()
