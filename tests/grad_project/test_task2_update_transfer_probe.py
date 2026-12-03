import unittest

import torch

from lerobot.grad_project.tools.task2_update_transfer_probe import combine_gradients, focus_slice


class TransferProbeTest(unittest.TestCase):
    def test_split_loss_reconstructs_full_gradient(self):
        torch.manual_seed(12)
        w = torch.randn(3, 6, requires_grad=True)
        losses = (w * torch.randn(3, 6) - torch.randn(3, 6)).square()
        full = torch.autograd.grad(losses.mean(), w, retain_graph=True)[0]
        arm = torch.autograd.grad(losses[:, :5].mean(), w, retain_graph=True)[0]
        grip = torch.autograd.grad(losses[:, 5].mean(), w)[0]
        torch.testing.assert_close(combine_gradients(arm, grip, "full"), full)
        self.assertIsNone(combine_gradients(None, None, "full"))

    def test_reference_window_ends_at_opening(self):
        window = focus_slice(100, 147)
        self.assertEqual(list(range(100, 150))[window], list(range(133, 148)))
        for release in [113, 150]:
            with self.assertRaises(ValueError):
                focus_slice(100, release)

    def test_fresh_adam_conditions_are_independent(self):
        base = torch.tensor([1., -2., .5])
        p = torch.nn.Parameter(base.clone())
        results = []
        for _ in range(2):
            with torch.no_grad():
                p.copy_(base)
            optimizer = torch.optim.AdamW([p], lr=2e-6, betas=(.9, .95), weight_decay=1e-10)
            p.grad = torch.tensor([.3, -.1, .5])
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            results.append(p.detach().clone())
        torch.testing.assert_close(results[0], results[1], atol=0, rtol=0)
        self.assertFalse(torch.equal(results[0], base))


if __name__ == "__main__":
    unittest.main()
