"""Small mathematical and split-isolation checks; no CUDA required."""

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import unittest
import torch
from mimo64_lab.lab import (
    channel_error_energy,
    equalize,
    rows_with_split,
    specification,
)


class LabTests(unittest.TestCase):
    def test_nmse_broadcast_batch_and_separate_users(self):
        reference = torch.ones(1, 1, 2, 2, 2, 3, 4, dtype=torch.complex64)
        reference[:, :, :, 1] *= 2
        prediction = reference.expand(3, -1, -1, -1, -1, -1, -1).clone()
        prediction[:, :, :, 0] *= 1.5
        prediction[:, :, :, 1] *= 2
        error, energy = channel_error_energy(prediction, reference, 3)
        torch.testing.assert_close(
            error / energy, torch.tensor([0.25, 1.0], dtype=torch.float64)
        )
        perfect_error, perfect_energy = channel_error_energy(reference, reference, 3)
        self.assertEqual(float(perfect_error.sum()), 0.0)
        torch.testing.assert_close(perfect_energy, energy)

    def test_group_disjointness(self):
        cfg = specification()["config"]
        cfg.update(modulations=["qpsk", "qam16", "qam64"], drops_per_cell=12)
        seen = {}
        for row, split in rows_with_split(cfg):
            previous = seen.setdefault(row["channel_id"], split)
            self.assertEqual(split, previous)
        self.assertEqual(set(seen.values()), {"train", "val", "test"})

    def test_stream_solve_matches_reference_and_has_gradients(self):
        from sionna.phy.mimo import lmmse_equalizer

        torch.manual_seed(7)
        b, r, u, l, t, f = 2, 64, 2, 2, 2, 3
        h = torch.randn(b, 1, r, u, l, t, f, dtype=torch.complex64, requires_grad=True)
        y = torch.randn(b, 1, r, t, f, dtype=torch.complex64)
        sample = dict(
            y=y,
            noise_var=torch.tensor(0.7),
            data_mask=torch.ones(u, l, t, f, dtype=torch.bool),
        )
        x, var = equalize(h, sample)
        matrix = h[:, 0].permute(0, 4, 5, 1, 2, 3).reshape(b, t, f, r, u * l)
        covariance = 0.7 * torch.eye(r, dtype=h.dtype).expand(b, t, f, r, r)
        ref, refvar = lmmse_equalizer(y[:, 0].permute(0, 2, 3, 1), matrix, covariance)
        ref = ref.permute(0, 3, 1, 2).reshape_as(x)
        refvar = refvar.permute(0, 3, 1, 2).reshape_as(var)
        torch.testing.assert_close(x, ref, rtol=2e-4, atol=2e-5)
        torch.testing.assert_close(var, refvar, rtol=2e-4, atol=2e-5)
        (x.abs().square().mean() + var.mean()).backward()
        self.assertTrue(torch.isfinite(h.grad).all())
        self.assertGreater(float(h.grad.abs().sum()), 0.0)


if __name__ == "__main__":
    unittest.main()
