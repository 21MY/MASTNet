"""Tests for training transforms and evaluation protocols."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import numpy as np
from PIL import Image
import torch
from torch.utils.data import DataLoader

from acsrnet.data import PairedDataset, ScaleBatches
from acsrnet.evaluate import evaluate
from acsrnet.model import crop_valid
from mastnet.evaluate import detection_metrics


class ProtocolTests(unittest.TestCase):
    def test_fourfold_pairs_keep_x3_context_outside_loss(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            lr = np.arange(18, dtype=np.uint8).reshape(2, 3, 3)
            hr = lr.repeat(3, 0).repeat(3, 1)
            hr[:, -1] = 255
            for name, image in [('lr', lr), ('hr', hr)]:
                Image.fromarray(image).save(root / (name + '.png'))
            manifest = root / 'pairs.jsonl'
            manifest.write_text(json.dumps(dict(lr='lr.png', hr='hr.png', relative_gsd=3,
                                                scale=3, valid_hw=[6, 8])), encoding='utf-8')
            plain = PairedDataset(manifest)
            train = PairedDataset(manifest, fourfold_flips=True)
            self.assertEqual((len(plain), len(train)), (1, 4))
            self.assertEqual(sorted(next(iter(ScaleBatches(train.keys, 4)))), list(range(4)))
            batch = next(iter(DataLoader(train, batch_size=4)))
            valid = crop_valid(batch['hr'], 6, 8, batch['valid_yx'].tolist())
            for i, dims in enumerate([(), (-1,), (-2,), (-2, -1)]):
                torch.testing.assert_close(batch['lr'][i], plain[0]['lr'].flip(dims))
                torch.testing.assert_close(valid[i], plain[0]['hr'][..., :8].flip(dims))
            self.assertLess(valid.max().item(), 1)

    def test_fixed_condition_preserves_head(self):
        class Probe(torch.nn.Module):
            def forward(self, lr, gsd, scale):
                self.observed = (gsd.tolist(), scale)
                return torch.nn.functional.interpolate(lr, scale_factor=scale)
        model = Probe()
        pair = dict(lr=torch.zeros(1, 3, 6, 7), hr=torch.ones(1, 3, 18, 21),
                    gsd=torch.tensor([3.]), scale=torch.tensor([3]), valid_hw=[[18, 20]])
        for fixed, expected in [(1, 1), (4, 4), (None, 3)]:
            metrics = evaluate(model, [pair], 'cpu', fixed_gsd=fixed)
            self.assertEqual(model.observed, ([expected], 3))
            self.assertEqual(metrics['by_scale']['3']['images'], 1)

    def test_detection_output(self):
        box = SimpleNamespace(mp=0.75, mr=0.5, map75=0.61)
        result = SimpleNamespace(box=box, results_dict={'metrics/mAP50(B)': 0.8})
        metrics = detection_metrics(result)
        self.assertAlmostEqual(metrics['metrics/F1(B)'], 0.6)
        self.assertEqual(metrics['metrics/AP75(B)'], 0.61)
        self.assertEqual(metrics['metrics/mAP50(B)'], 0.8)
        box.mp = box.mr = 0
        self.assertEqual(detection_metrics(result)['metrics/F1(B)'], 0.0)
