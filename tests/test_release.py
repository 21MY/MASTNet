import json
from pathlib import Path
import tempfile
import unittest
import numpy as np
from PIL import Image
import torch
from acsrnet.model import ACSRGenerator, UNetDiscriminator, train_step
from acsrnet.data import PairedDataset, ScaleBatches, assert_disjoint
from acsrnet.metrics import image_metrics
from gcid.prepare import prepare
from gcid.degradation import calibrate_manifest, area_downsample, write_rgb
from mastnet.model import MASTDetectionModel
from mastnet.csfuse import CSFuse
from mastnet.data import validate_split_index

ROOT = Path(__file__).resolve().parents[1]
torch.set_num_threads(2)


class ReleaseTests(unittest.TestCase):
    def test_all_scale_heads_and_condition_gradients(self):
        g = ACSRGenerator(channels=8, num_blocks=8, condition_dim=8)
        for scale in (2, 3, 4):
            g.zero_grad(set_to_none=True)
            x = torch.rand(2, 3, 7, 11)
            y = g(x, torch.tensor([2., 4.]), scale=scale)
            self.assertEqual(y.shape, (2, 3, 7 * scale, 11 * scale))
            y.square().mean().backward()
            self.assertGreater(g.upsamplers[str(scale)][0].weight.grad.abs().sum(), 0)
            self.assertGreater(g.encoder.mlp[0].weight.grad.abs().sum(), 0)

    def test_paper_graph_geometry_and_parameter_count(self):
        model = MASTDetectionModel(ROOT / "configs/models/MASTNet.yaml").eval()
        self.assertEqual(sum(p.numel() for p in model.parameters()), 4030391)
        layers = {}
        hooks = [model.model[i].register_forward_hook(
            lambda _m, _x, y, i=i: layers.update({i: tuple(y.shape)})) for i in (2, 8, 13, 19, 34, 35, 36, 37)]
        with torch.inference_mode():
            out = model(torch.zeros(1, 3, 600, 800))
        for h in hooks:
            h.remove()
        self.assertEqual([layers[i][1:] for i in (2, 8, 13, 19)],
                         [(32, 150, 200), (64, 75, 100), (128, 38, 50), (256, 19, 25)])
        self.assertEqual([layers[i][1] for i in (34, 35, 36, 37)], [64] * 4)
        self.assertTrue(torch.isfinite(out[0]).all())

    def test_detection_foreground_and_empty_loss_backward(self):
        model = MASTDetectionModel(ROOT / "configs/models/MASTNet.yaml").train()
        image = torch.rand(2, 3, 64, 96)
        for n in (2, 0):
            model.zero_grad(set_to_none=True)
            batch = dict(img=image, batch_idx=torch.arange(n).float(), cls=torch.zeros(n, 1),
                         bboxes=torch.tensor([[.5, .5, .2, .2]] * n).reshape(n, 4))
            loss, _ = model.loss(batch)
            loss.sum().backward()
            self.assertTrue(torch.isfinite(loss).all())
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_signed_mean_competition_formula(self):
        model = CSFuse(4, 4).double()
        model.interact.weight.data.fill_(1)
        model.interact.bias.data.zero_()
        x = torch.tensor([-3., -1., 1., 2.], dtype=torch.double).reshape(1, 1, 2, 2).repeat(1, 4, 1, 1)
        logits = x[:, :1].flatten(1)
        expected = x * (4 * torch.softmax(logits / (logits.mean(1, keepdim=True) + model.eps), 1)).reshape(1, 1, 2, 2)
        torch.testing.assert_close(model.group_competition(x), expected)

    def test_rectangular_pairs_grouping_and_x3_valid_region(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            rng = np.random.default_rng(9)
            for name in ("a", "b"):
                Image.fromarray(rng.integers(0, 256, (48, 64, 3), dtype=np.uint8)).save(root / (name + ".png"))
            (root / "sources.csv").write_text("source_id,image,site,split\na,a.png,plot1,train\nb,b.png,plot1,val\n")
            profiles = {str(s): [{"parameters": dict(scale=s, sigma_x=0, sigma_y=0, theta=0, sigma_base=0)}] for s in (2, 3, 4)}
            (root / "profile.json").write_text(json.dumps({"profiles": profiles}))
            prepare(root / "sources.csv", root / "profile.json", root / "pairs", 24, 32)
            train = PairedDataset(root / "pairs/train.jsonl")
            val = PairedDataset(root / "pairs/val.jsonl")
            assert_disjoint(train, val)
            self.assertEqual(train[1]["lr"].shape[-2:], (8, 11))
            self.assertEqual(train[1]["hr"].shape[-2:], (24, 33))
            self.assertEqual(train[1]["valid_hw"].tolist(), [24, 32])
            batches = list(ScaleBatches(train.keys, 8))
            self.assertEqual(len(batches), 3)
            with self.assertRaises(ValueError):
                assert_disjoint(train, train)

    def test_psnr_ssim_known_constants(self):
        a, b = torch.full((1, 3, 16, 20), .5), torch.full((1, 3, 16, 20), .6)
        psnr, ssim = image_metrics(a, b, crop=0)
        self.assertAlmostEqual(float(psnr), 20, places=5)
        self.assertAlmostEqual(float(ssim), (2 * .5 * .6 + .01**2) / (.5**2 + .6**2 + .01**2), places=6)

    def test_shared_calibration_and_test_exclusion(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            high = np.random.default_rng(3).random((24, 36, 3))
            write_rgb(root / "hr.png", high)
            # Fit on quantized HR so the identity candidate has only LR rounding error.
            from gcid.degradation import read_rgb
            high = read_rgb(root / "hr.png")
            for scale in (2, 3, 4):
                write_rgb(root / f"lr{scale}.png", area_downsample(high, scale))
            text = "hr,lr,scale,split\n" + "".join(f"hr.png,lr{s}.png,{s},train\n" for s in (2, 3, 4))
            (root / "pairs.csv").write_text(text)
            calibrate_manifest(root / "pairs.csv", root / "shared.json", 2, 1., 42, "shared")
            profile = json.loads((root / "shared.json").read_text())
            tuples = [{k: v for k, v in p[0]["parameters"].items() if k != "scale"} for p in profile["profiles"].values()]
            self.assertEqual(tuples, [tuples[0]] * 3)
            (root / "pairs.csv").write_text(text.replace(",train", ",test"))
            with self.assertRaises(ValueError):
                calibrate_manifest(root / "pairs.csv", root / "bad.json", 2, 1., 42)

    def test_detection_index_rejects_frame_and_site_leakage(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("a", "b", "c"):
                (root / (name + ".png")).touch()
            index = root / "index.csv"
            header = "source_id,site,split,image\n"
            good = "a,plot1,train,a.png\nb,plot1,val,b.png\nc,plot4,test,c.png\n"
            index.write_text(header + good)
            self.assertEqual(len(validate_split_index(root, index)), 3)
            for invalid in (good.replace("b,plot1,val", "a,plot1,val"), good.replace("c,plot4,test", "c,plot1,test")):
                index.write_text(header + invalid)
                with self.assertRaises(ValueError):
                    validate_split_index(root, index)


if __name__ == "__main__":
    unittest.main(verbosity=2)
