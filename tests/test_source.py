"""Tests use designed arrays and randomly initialized networks only."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
import sys
from unittest.mock import patch

import numpy as np
import torch

from demo import errors
import paired_ivim as paired
from src import evaluation_protocol as protocol
from src import utils
from src.PIA import PIA, CNN_PIA, UNetRefiner


class MetricTests(unittest.TestCase):
    def test_gamma_scope(self):
        with patch.object(sys, "path", [str(Path(__file__).resolve().parents[1] / "src"), *sys.path]):
            import gamma_multiseed as gamma
        matched = list(gamma.selected_plan(True))
        full = list(gamma.selected_plan(False))
        self.assertEqual(matched, full[:8])
        self.assertEqual(len(set(full)), 32)
        for encoder in ("cnn", "mlp"):
            self.assertIn((encoder, 42, 5, "original_order"), matched)
            for weight in (2, 5, 10):
                self.assertIn((encoder, 42, weight, "paired"), matched)

    def test_same_map_discrepancy(self):
        core = np.zeros((10, 10), dtype=bool)
        core[2:8, 2:8] = True
        whole = np.ones_like(core)
        truth = np.where(core, .010, .030)
        rows = []
        for rim_val, core_val in [(36, 22), (20, 10)]:
            ds = np.where(core, core_val, rim_val) / 1000
            dt = np.full_like(ds, .001)
            row = paired.measure((dt, ds), truth, whole, ~core, core, (0., .070))
            rel, physical, recovery, contrast = errors(rim_val, core_val)
            np.testing.assert_allclose(row[:4], [rel, physical/1000, contrast, recovery])
            rows.append(row)
        summary = paired.summarize([rows, rows[::-1], [rows[0], rows[0]]])
        self.assertEqual(summary['relative'], 1)
        self.assertEqual(summary['physical'], 1)
        self.assertEqual(summary['large_relative'], 1)
        self.assertEqual(summary['n'], 3)
        self.assertLess(summary['wilson'][0], 1/3)
        self.assertGreater(summary['wilson'][1], 1/3)

    def test_baseline_is_voxel_weighted_and_excludes_air(self):
        with TemporaryDirectory() as folder:
            for i, labels, signal in [(1, [1, 2], [40., 2.]), (2, [2, 2], [3., 4.])]:
                np.save(Path(folder) / f"{i:04d}_TissueType.npy", [labels])
                np.save(Path(folder) / f"{i:04d}_gtDWIs.npy", np.array([signal])[..., None])
            self.assertEqual(protocol.training_mean_s0(folder, [1, 2]), 3.)

    def test_noise_needs_calibration_and_repeats(self):
        with patch.object(protocol, 'AVG_S0', None):
            with self.assertRaisesRegex(ValueError, 'PIA_AVG_S0'):
                protocol.noise_components(1, .05, (3, 3))
        with patch.object(protocol, 'AVG_S0', .5):
            a = protocol.noise_components(1, .05, (3, 3))
            b = protocol.noise_components(1, .05, (3, 3))
            np.testing.assert_array_equal(a, b)

    def test_fit_and_mask(self):
        pars = [.09, .0011, .027]
        signal = utils.funcBiExp(paired.B, *pars)
        array = np.stack([signal, np.zeros_like(signal)])[None, ...]
        est = utils.fit_biExponential_model(array, paired.B)
        np.testing.assert_allclose(est[0, 0], pars, atol=1e-5)
        np.testing.assert_array_equal(est[0, 1], np.zeros(3))
        result = utils.rRMSE(np.array([1., 1., 2.]), np.ones(3), np.array([8, 2, 1]))
        self.assertEqual(result, (0., 0.))

    def test_unexpected_weights_are_rejected_before_loading(self):
        with TemporaryDirectory() as folder:
            name = next(iter(paired.CHECKPOINTS))
            (Path(folder) / name).write_bytes(b'untrusted')
            with self.assertRaisesRegex(ValueError, 'Unexpected weights'):
                paired.model(PIA, name, Path(folder))


class NetworkTests(unittest.TestCase):
    @torch.inference_mode()
    def test_network_interfaces(self):
        torch.set_num_threads(1)
        torch.manual_seed(7)
        x = torch.ones(1, 8, 16, 16)
        mlp = PIA().eval()(x.permute(0, 2, 3, 1).reshape(-1, 8))[-3:]
        cnn = CNN_PIA().eval()(x)
        refiner = UNetRefiner().eval()
        for encoded in (mlp, cnn):
            maps = torch.stack([p.reshape(16, 16) for p in encoded])
            out = refiner(maps.unsqueeze(0))
            self.assertEqual(tuple(out.shape), (1, 3, 16, 16))
            self.assertTrue(torch.isfinite(out).all())


if __name__ == '__main__':
    unittest.main()
