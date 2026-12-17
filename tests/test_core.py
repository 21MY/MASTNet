import json
import math
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from acsrnet.model import ACSRGenerator, UNetDiscriminator, generator_loss, train_step
from mastnet.csfuse import CSFuse
from mastnet.dynamic_auxiliary_loss import DynamicAuxiliaryBoxLoss
from acsrnet.blocks import GCDResidualBlock, HighPass
from gcid.degradation import (
    DegradationParameters, area_downsample, calibrate_pair, degrade,
    gaussian_kernel, generate_dataset, incremental_blur, read_rgb, write_rgb,
)
from mastnet.wavelet_persistence import WaveletPersistence, haar_dwt, haar_iwt, persistence_map


torch.set_num_threads(2)


class AuxiliaryLossTests(unittest.TestCase):
    def test_hand_calculated_original_boxes(self):
        criterion = DynamicAuxiliaryBoxLoss(1, 1, 0)
        p = torch.tensor([[0., 0., 2., 2.]], dtype=torch.double)
        t = torch.tensor([[1., 0., 3., 2.]], dtype=torch.double)
        actual = criterion(p, t, (10, 10), distance_weight=1)
        self.assertAlmostEqual(actual.item(), 1 - 1 / 3 + 1 / 13, places=12)

    def test_hand_calculated_expanded_boxes(self):
        criterion = DynamicAuxiliaryBoxLoss(2, 2, 0)
        p = torch.tensor([[0., 0., 2., 2.]], dtype=torch.double)
        t = torch.tensor([[1., 0., 3., 2.]], dtype=torch.double)
        actual = criterion.components(p, t, (10, 10), distance_weight=2)
        self.assertAlmostEqual(actual["dynamic_iou"].item(), 12 / 20, places=12)
        self.assertAlmostEqual(actual["loss"].item(), 1 - 12 / 20 + 2 / 13, places=12)

    def test_identical_boxes_zero_loss_and_finite_gradient(self):
        p = torch.tensor([[1., 2., 5., 8.]], requires_grad=True)
        loss = DynamicAuxiliaryBoxLoss(.5, 1.5, 4)(p, p.detach(), (100, 100))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())

    def test_small_expansion_large_contraction(self):
        t = torch.tensor([[0., 0., 1., 1.], [0., 0., 10., 10.]])
        result = DynamicAuxiliaryBoxLoss(.5, 1.5, 4).components(t, t, (10, 10))
        self.assertGreater(result["ratio"][0], 1)
        self.assertLess(result["ratio"][1], 1)
        self.assertGreater(result["distance_weight"][0], result["distance_weight"][1])

    def test_coordinate_scaling_invariance(self):
        p = torch.tensor([[.1, .2, 5., 7.], [2., 3., 7., 9.]], dtype=torch.double)
        t = torch.tensor([[1., 1., 6., 8.], [1., 2., 8., 10.]], dtype=torch.double)
        criterion = DynamicAuxiliaryBoxLoss(.5, 1.5, 4)
        torch.testing.assert_close(criterion(p, t, (20, 30)), criterion(p * 4, t * 4, (80, 120)))

    def test_batched_image_size_and_weights(self):
        p = torch.tensor([[[0., 0., 2., 2.], [1., 1., 3., 3.]]] * 3)
        t = p + .5
        size = torch.tensor([[[10., 20.]], [[20., 30.]], [[30., 40.]]])
        criterion = DynamicAuxiliaryBoxLoss(.5, 1.5, 4, reduction="none")
        self.assertEqual(criterion(p, t, size, torch.ones(3, 1)).shape, (3, 2))

    def test_empty_foreground_is_differentiable(self):
        p = torch.empty(0, 4, requires_grad=True)
        loss = DynamicAuxiliaryBoxLoss(.5, 1.5, 4)(p, p.detach(), (20, 30))
        self.assertEqual(loss.item(), 0)
        loss.backward()
        self.assertEqual(p.grad.shape, (0, 4))

    def test_disjoint_boxes_backward(self):
        p = torch.tensor([[20., 30., 22., 32.]], requires_grad=True)
        t = torch.tensor([[0., 0., 2., 3.]])
        loss = DynamicAuxiliaryBoxLoss(.5, 1.5, 4)(p, t, (100, 100))
        loss.backward()
        self.assertTrue(torch.isfinite(p.grad).all())
        self.assertGreater(p.grad.abs().sum(), 0)

    def test_aspect_penalty_hand_calculation(self):
        p = torch.tensor([[0., 0., 4., 2.]], dtype=torch.double)
        t = torch.tensor([[0., 0., 2., 4.]], dtype=torch.double)
        parts = DynamicAuxiliaryBoxLoss(1, 1, 0).components(p, t, (10, 10))
        v = 4 / math.pi**2 * (math.atan(.5) - math.atan(2))**2
        expected = v * v / (1 - 1/3 + v)
        self.assertAlmostEqual(parts["aspect_penalty"].item(), expected, places=12)


class WaveletTests(unittest.TestCase):
    def test_haar_known_coefficients(self):
        x = torch.tensor([[[[1., 2.], [3., 4.]]]])
        actual = [b.item() for b in haar_dwt(x)]
        self.assertEqual(actual, [5., -1., -2., 0.])

    def test_haar_inverse_even_odd_rectangular(self):
        for h, w in ((8, 12), (7, 11), (1, 1), (1, 5), (6, 7)):
            with self.subTest(size=(h, w)):
                x = torch.randn(2, 3, h, w, dtype=torch.double)
                torch.testing.assert_close(haar_iwt(haar_dwt(x), (h, w)), x,
                                           atol=1e-14, rtol=1e-14)

    def test_haar_energy_conservation(self):
        x = torch.randn(2, 3, 8, 10, dtype=torch.double)
        torch.testing.assert_close(sum(b.square().sum() for b in haar_dwt(x)), x.square().sum())

    def test_direction_convention(self):
        column_edges = torch.tensor([[[[1., -1.], [1., -1.]]]])
        row_edges = column_edges.transpose(-1, -2)
        self.assertEqual([b.item() for b in haar_dwt(column_edges)], [0., 2., 0., 0.])
        self.assertEqual([b.item() for b in haar_dwt(row_edges)], [0., 0., 2., 0.])

    def test_persistence_formula_and_bounds(self):
        fine = torch.tensor([0., 2., -3.], dtype=torch.double)
        coarse = torch.tensor([0., -2., 4.], dtype=torch.double)
        result = persistence_map(fine, coarse, 1e-6)
        torch.testing.assert_close(result, torch.tensor([0., 4 / (8 + 1e-6), 12 / (25 + 1e-6)], dtype=torch.double))
        self.assertTrue(((result >= 0) & (result <= .5)).all())

    def test_zero_initialization_exact_identity(self):
        model = WaveletPersistence(4)
        x = torch.randn(2, 4, 13, 15, requires_grad=True)
        output = model(x)
        self.assertTrue(torch.equal(output, x))
        output.square().mean().backward()
        self.assertGreater(model.alpha.grad.abs(), 0)
        torch.testing.assert_close(x.grad, 2 * x.detach() / x.numel())

    def test_zero_ll_residual(self):
        model = WaveletPersistence(4)
        model.alpha.data.fill_(.2)
        x = torch.randn(2, 4, 12, 16)
        _, details = model(x, return_details=True)
        residual_ll = haar_dwt(details["residual"])[0]
        torch.testing.assert_close(residual_ll, torch.zeros_like(residual_ll), atol=1e-7, rtol=0)

    def test_active_gates_receive_gradients(self):
        model = WaveletPersistence(3)
        model.alpha.data.fill_(.2)
        model(torch.randn(2, 3, 9, 13)).square().mean().backward()
        for name, parameter in model.named_parameters():
            with self.subTest(name=name):
                self.assertIsNotNone(parameter.grad)
                self.assertTrue(torch.isfinite(parameter.grad).all())
                self.assertGreater(parameter.grad.abs().sum(), 0)


class CSFuseTests(unittest.TestCase):
    def test_shapes_backward_and_initial_context(self):
        torch.manual_seed(20)
        model = CSFuse(8, 16)
        a = torch.randn(2, 8, 9, 13, requires_grad=True)
        b = torch.randn(2, 16, 9, 13, requires_grad=True)
        output, details = model((a, b), return_details=True)
        self.assertEqual(output.shape, b.shape)
        self.assertTrue(torch.equal(output, details["coordinate"]))
        self.assertEqual(details["mix"].abs().sum(), 0)
        self.assertTrue(((details["mask"] == 0) | (details["mask"] == 1)).all())
        output.square().mean().backward()
        for parameter in (a, b, model.interact.weight, model.mix.weight, model.context[-1].weight):
            self.assertTrue(torch.isfinite(parameter.grad).all())
            self.assertGreater(parameter.grad.abs().sum(), 0)

    def test_uniform_competition_preserves_group_magnitude(self):
        model = CSFuse(8, 16).double()
        model.interact.weight.data.zero_()
        model.interact.bias.data.fill_(2)
        x = torch.randn(2, 16, 7, 9, dtype=torch.double)
        torch.testing.assert_close(model.group_competition(x), x)

    def test_constant_and_single_pixel_inputs(self):
        for shape in ((2, 16, 5, 7), (1, 16, 1, 1)):
            model = CSFuse(8, 16)
            x2 = torch.ones(shape)
            x1 = torch.ones(shape[0], 8, shape[2], shape[3])
            out = model((x1, x2))
            self.assertTrue(torch.isfinite(out).all())
            out.square().mean().backward()
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    def test_group_recalibration_uses_reference_statistics(self):
        model = CSFuse(4, 8, norm_groups=4).double()
        x = torch.arange(1., 33., dtype=torch.double).reshape(1, 8, 2, 2)
        xc = x + 3
        reference = x.reshape(1, 4, -1)
        expected = (xc.reshape_as(reference) - reference.mean(-1, keepdim=True)) / (
            (reference.var(-1, unbiased=False, keepdim=True) + model.eps**2).sqrt() + model.eps)
        torch.testing.assert_close(model.recalibrate(xc, x), expected.reshape_as(x))


class GCDTests(unittest.TestCase):
    def test_highpass_removes_constant(self):
        x = torch.ones(2, 4, 9, 11, dtype=torch.double)
        torch.testing.assert_close(HighPass(4).double()(x), torch.zeros_like(x))

    def test_film_formula(self):
        block = GCDResidualBlock(4, 3, alpha_init=.2).double()
        block.fusion.weight.data.zero_()
        block.fusion.bias.data.fill_(3)
        block.affine.weight.data.zero_()
        block.affine.bias.data[:4].fill_(math.atanh(.5))
        block.affine.bias.data[4:].fill_(2)
        x = torch.randn(2, 4, 5, 7, dtype=torch.double)
        torch.testing.assert_close(block(x, torch.ones(2, 3, dtype=torch.double)), x + .7,
                                   atol=1e-7, rtol=1e-7)

    def test_condition_and_both_branches_have_gradient(self):
        block = GCDResidualBlock(8, 4)
        x = torch.randn(2, 8, 7, 9, requires_grad=True)
        z = torch.randn(2, 4, requires_grad=True)
        block(x, z).square().mean().backward()
        for parameter in (x, z, block.spatial[0].weight, block.detail[2].weight):
            self.assertGreater(parameter.grad.abs().sum(), 0)
            self.assertTrue(torch.isfinite(parameter.grad).all())


class GANTests(unittest.TestCase):
    def test_x4_geometry_residual_and_conditions(self):
        model = ACSRGenerator(channels=8, condition_dim=8)
        self.assertEqual(len(model.blocks), 8)
        lr = torch.randn(2, 3, 7, 11)
        a = model(lr, torch.tensor([2., 4.]), return_components=True)
        self.assertEqual(a["sr"].shape, (2, 3, 28, 44))
        torch.testing.assert_close(a["sr"], a["baseline"] + a["residual"])
        torch.testing.assert_close(a["baseline"], F.interpolate(lr, scale_factor=4, mode="bicubic", align_corners=False))
        self.assertGreater((model(lr, 2.) - model(lr, 4.)).abs().sum(), 0)

    def test_discriminator_full_resolution_logits(self):
        model = UNetDiscriminator(8)
        for shape in ((2, 3, 32, 40), (1, 3, 31, 43)):
            self.assertEqual(model(torch.randn(shape)).shape, (shape[0], 1, shape[2], shape[3]))

    def test_residual_l1_matches_image_l1(self):
        baseline, residual, hr = [torch.randn(2, 3, 12, 16) for _ in range(3)]
        loss = generator_loss(torch.zeros(2, 1, 12, 16), residual, hr, baseline)
        torch.testing.assert_close(loss["reconstruction"], F.l1_loss(baseline + residual, hr))
        self.assertAlmostEqual(loss["adversarial"].item(), math.log(2), places=6)

    def test_optimizer_updates_both_networks(self):
        torch.manual_seed(10)
        g = ACSRGenerator(channels=8, num_blocks=2, condition_dim=8)
        d = UNetDiscriminator(8)
        og, od = torch.optim.Adam(g.parameters(), 1e-3), torch.optim.Adam(d.parameters(), 1e-3)
        before_g, before_d = g.input_conv.weight.detach().clone(), d.input_conv.weight.detach().clone()
        metrics = train_step(g, d, torch.rand(2, 3, 8, 10), torch.rand(2, 3, 32, 40),
                             torch.tensor([2., 4.]), og, od)
        self.assertTrue(all(math.isfinite(value) for value in metrics.values()))
        self.assertFalse(torch.equal(before_g, g.input_conv.weight))
        self.assertFalse(torch.equal(before_d, d.input_conv.weight))
        self.assertTrue(all(p.grad is None for p in d.parameters()))
        self.assertTrue(all(p.requires_grad for p in d.parameters()))
        self.assertGreater(g.encoder.mlp[0].weight.grad.abs().sum(), 0)

    def test_checkpoint_roundtrip(self):
        g = ACSRGenerator(channels=8, num_blocks=2, condition_dim=8).eval()
        lr = torch.rand(1, 3, 5, 7)
        with tempfile.TemporaryDirectory() as directory:
            checkpoint_path = Path(directory) / "model.pt"
            torch.save({"generator": g.state_dict(), "generator_config": g.config}, checkpoint_path)
            loaded = torch.load(checkpoint_path, weights_only=True)
            restored = ACSRGenerator(**loaded["generator_config"]).eval()
            restored.load_state_dict(loaded["generator"])
            torch.testing.assert_close(restored(lr, 4), g(lr, 4), atol=0, rtol=0)


class DegradationTests(unittest.TestCase):
    def test_kernel_symmetry_normalization_and_rotation(self):
        a = gaussian_kernel(1, 2, 0)
        b = gaussian_kernel(1, 2, math.pi / 2)
        self.assertAlmostEqual(a.sum(), 1)
        np.testing.assert_allclose(a, a[::-1, ::-1], atol=1e-15)
        np.testing.assert_allclose(a.T, b, atol=1e-15)

    def test_constant_image_blur(self):
        x = np.full((20, 24, 3), .37)
        result = incremental_blur(x, DegradationParameters(4, 1, 2, .3, 0))
        np.testing.assert_allclose(result, x, atol=1e-14)

    def test_area_exact_block_means(self):
        x = np.arange(48).reshape(6, 8, 1)
        y = area_downsample(x, 2)
        for row in range(3):
            for column in range(4):
                self.assertEqual(y[row, column, 0], x[row*2:row*2+2, column*2:column*2+2].mean())

    def test_noise_variance_scales_linearly(self):
        x = np.full((512, 512, 3), .5)
        p = DegradationParameters(4, 0, 0, 0, .02)
        residual = degrade(x, p, np.random.default_rng(33), clip=False) - .5
        self.assertAlmostEqual(residual.var() / (.02**2 * 4), 1, delta=.03)

    def test_seed_reproducibility(self):
        x = np.random.default_rng(2).random((24, 32, 3))
        p = DegradationParameters(4, 1, .5, .7, .01)
        np.testing.assert_array_equal(degrade(x, p, np.random.default_rng(9)),
                                      degrade(x, p, np.random.default_rng(9)))

    def test_all_three_scales(self):
        x = np.random.default_rng(4).random((48, 72, 3))
        for scale in (2, 3, 4):
            p = DegradationParameters(scale, 0, 0, 0, 0)
            y = degrade(x, p, np.random.default_rng(0))
            self.assertEqual(y.shape, (48 // scale, 72 // scale, 3))
            np.testing.assert_allclose(y, area_downsample(x, scale))

    def test_calibrate_identity(self):
        hr = np.random.default_rng(5).random((48, 48, 3))
        lr = area_downsample(hr, 4)
        result = calibrate_pair(hr, lr, 4, np.random.default_rng(1), trials=8)
        self.assertEqual(result["score"], 0)
        self.assertEqual(result["parameters"]["sigma_x"], 0)
        self.assertEqual(result["parameters"]["sigma_base"], 0)

    def test_calibrate_noise_estimate(self):
        hr = np.full((256, 256, 3), .5)
        lr = .5 + np.random.default_rng(13).normal(0, .02, (64, 64, 3))
        result = calibrate_pair(hr, lr, 4, np.random.default_rng(0), trials=2)
        self.assertAlmostEqual(result["parameters"]["sigma_base"], .01, delta=.0005)

    def test_dataset_spatial_alignment_and_quantization(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            write_rgb(source / "image.png", np.random.default_rng(7).random((48, 64, 3)))
            parameters = dict(scale=4, sigma_x=0, sigma_y=0, theta=0, sigma_base=0)
            profile = root / "profile.json"
            profile.write_text(json.dumps({"profiles": {"4": [{"parameters": parameters}]}}))
            generate_dataset(source, profile, root / "dataset", 4, 8, 2, 5)
            original = read_rgb(source / "image.png")
            rows = [json.loads(line) for line in (root / "dataset/manifest.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            for row in rows:
                x, y, w, h = row["crop_xywh"]
                hr, lr = read_rgb(root / "dataset" / row["hr"]), read_rgb(root / "dataset" / row["lr"])
                np.testing.assert_array_equal(hr, original[y:y+h, x:x+w])
                np.testing.assert_allclose(lr, area_downsample(hr, 4), atol=.5/255 + 1e-12)

    def test_dataset_halo_matches_full_image_blur(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source = root / "source"
            source.mkdir()
            # A narrow margin exercises crops whose blur support touches source edges.
            write_rgb(source / "image.png", np.random.default_rng(7).random((35, 37, 3)))
            parameters = dict(scale=4, sigma_x=1.7, sigma_y=.8, theta=.7, sigma_base=0)
            profile = root / "profile.json"
            profile.write_text(json.dumps({"profiles": {"4": [{"parameters": parameters}]}}))
            generate_dataset(source, profile, root / "dataset", 4, 8, 5, 5)
            full_blur = incremental_blur(read_rgb(source / "image.png"), DegradationParameters(**parameters))
            rows = [json.loads(line) for line in (root / "dataset/manifest.jsonl").read_text().splitlines()]
            for row in rows:
                x, y, w, h = row["crop_xywh"]
                expected = area_downsample(full_blur[y:y+h, x:x+w], 4)
                lr = read_rgb(root / "dataset" / row["lr"])
                np.testing.assert_allclose(lr, expected, atol=.5/255 + 1e-12)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA device required")
class CUDATests(unittest.TestCase):
    def test_mixed_precision_forward_backward(self):
        wavelet = WaveletPersistence(8).cuda()
        wavelet.alpha.data.fill_(.1)
        fusion = CSFuse(8, 16).cuda()
        block = GCDResidualBlock(16, 8).cuda()
        x1 = torch.randn(2, 8, 13, 17, device="cuda", requires_grad=True)
        x2 = torch.randn(2, 16, 13, 17, device="cuda", requires_grad=True)
        z = torch.randn(2, 8, device="cuda", requires_grad=True)
        with torch.autocast("cuda", dtype=torch.float16):
            out = block(fusion((wavelet(x1), x2)), z)
            loss = out.float().square().mean()
        loss.backward()
        for model in (wavelet, fusion, block):
            self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        self.assertTrue(torch.isfinite(x1.grad).all())

    def test_figure4_200x150_to_800x600(self):
        generator = ACSRGenerator().cuda().eval()
        discriminator = UNetDiscriminator().cuda().eval()
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16):
            out = generator(torch.rand(1, 3, 150, 200, device="cuda"), 4)
            logits = discriminator(out)
        self.assertEqual(out.shape, (1, 3, 600, 800))
        self.assertEqual(logits.shape, (1, 1, 600, 800))
        self.assertTrue(torch.isfinite(out).all())
        self.assertTrue(torch.isfinite(logits).all())


if __name__ == "__main__":
    unittest.main(verbosity=2)
