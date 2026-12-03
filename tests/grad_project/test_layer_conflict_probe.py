"""Guard actual model-name grouping used by the full-FT diagnostic."""

import unittest

from lerobot.grad_project.tools.layer_conflict_probe import module_key
from lerobot.grad_project.tools.summarize_layer_conflict import canonical


CASES = [
        ("model.vlm_with_expert.vlm.model.text_model.layers.12.self_attn.q_proj.weight", "vlm.12.attention"),
        ("model.vlm_with_expert.vlm.model.text_model.model.layers.3.mlp.up_proj.weight", "vlm.03.mlp"),
        ("model.vlm_with_expert.vlm.model.vision_model.encoder.layers.2.self_attn.out_proj.bias", "vision.02.attention"),
        ("model.vlm_with_expert.lm_expert.layers.7.mlp.down_proj.weight", "expert.07.mlp"),
        ("model.vlm_with_expert.lm_expert.layers.7.input_layernorm.weight", "expert.07.norm"),
        ("model.state_proj.weight", "model.state_proj"),
    ]


class GroupingTest(unittest.TestCase):
    def test_checkpoint_parameter_names(self):
        for name, expected in CASES:
            with self.subTest(name=name):
                self.assertEqual(module_key(name), expected)

    def test_summarizer_merges_only_same_vlm_layer_and_component(self):
        self.assertEqual(canonical("expert.03.mlp"), "expert.03.mlp")
        self.assertEqual(canonical("ALL"), "ALL")
        for projection in ["q_proj", "k_proj"]:
            self.assertEqual(canonical(f"model.vlm_with_expert.vlm.model.text_model.layers.3.self_attn.{projection}"), "vlm.03.attention")


if __name__ == "__main__":
    unittest.main()
