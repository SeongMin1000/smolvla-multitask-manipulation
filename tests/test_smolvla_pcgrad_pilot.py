import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'project/scripts/train'))
from train_smolvla_pcgrad_pilot import fingerprint_tensors,split_sampler
from train_smolvla_same_color_pcgrad import SameColorBalancedSampler,TASK1_EPISODE_RANGES,TASK2_EPISODE_RANGES


class TestPilotControls(unittest.TestCase):
    def test_fingerprint_supports_bf16_and_changes(self):
        x=torch.tensor([1.,2.,3.],dtype=torch.bfloat16)
        original=x.clone()
        a=fingerprint_tensors([x]);b=fingerprint_tensors([x.clone()])
        self.assertEqual(a,b);self.assertTrue(torch.equal(x,original))
        x[0]=2.;self.assertNotEqual(a,fingerprint_tensors([x]))

    def test_excluded_episodes_never_sampled_and_replay_matches(self):
        cache=Path.home()/'.cache/huggingface/lerobot/eslab1234'
        paths=[cache/'smolvla_task1_hil_575_285k_v4_120ep_trimmed_merged/meta/episodes/chunk-000/file-000.parquet',
               cache/'smolvla_task2_hil_575_285k_v4_127ep_trimmed_merged/meta/episodes/chunk-000/file-000.parquet']
        if not all(p.exists() for p in paths):self.skipTest('Local datasets unavailable')
        samplers=[SameColorBalancedSampler(*paths,TASK1_EPISODE_RANGES,TASK2_EPISODE_RANGES,16,42) for _ in range(2)]
        split={'Task1':[0,40,60,80,100],'Task2':[0,20,40,80,102]}
        for sampler in samplers:split_sampler(sampler,split)
        boundaries=[pd.read_parquet(p).dataset_to_index.to_numpy() for p in paths]
        for _ in range(100):
            a,b=[s.sample_step() for s in samplers]
            self.assertEqual(a,b)
            for task,indices,ends in zip(['Task1','Task2'],a[1:],boundaries,strict=True):
                episodes=np.searchsorted(ends,indices,side='right')
                self.assertFalse(set(episodes)&set(split[task]))


if __name__=='__main__':unittest.main()
