"""Offline checks using only deterministic synthetic images and bundled weights."""

import hashlib
import tempfile
import unittest
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from polarzw.fingerprint import fingerprint
from polarzw.images import read_rgb
from polarzw.model import WEIGHTS, load_model, sample
from polarzw.watermark import accepted, register, verify


class ModelChecks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model, cls.digest = load_model()
        rng = np.random.default_rng(42)
        cls.rgb = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)
        cls.other = rng.integers(0, 256, (256, 256, 3), dtype=np.uint8)

    @torch.inference_mode()
    def test_checkpoints(self):
        for seed in (17, 43, 83):
            with self.subTest(seed=seed):
                path = WEIGHTS / f"polar{seed}.pt"
                model, digest = load_model(path)
                self.assertEqual(digest, hashlib.sha256(path.read_bytes()).hexdigest())
                self.assertEqual(sum(p.numel() for p in model.parameters()), 27568)
                x = torch.arange(4096, device="cuda", dtype=torch.float32).view(1, 1, 64, 64) % 256
                output = model(sample(x))
                self.assertTrue(output.is_cuda and torch.isfinite(output).all().item())
                self.assertEqual(tuple(output.shape), (1, 8, 32))

    def test_boundaries(self):
        for bits, gap, expected in [
            (331, 0, False), (332, 4, True), (332, 5, False),
            (359, 5, False), (360, 255, True)
        ]:
            self.assertEqual(accepted(bits, gap), expected)

    def test_registration(self):
        with tempfile.TemporaryDirectory() as directory:
            photo = Path(directory) / "photo.png"
            record = Path(directory) / "record.npz"
            Image.fromarray(self.rgb).save(photo)
            rgb = read_rgb(photo)
            codes = fingerprint(rgb, self.model)
            self.assertEqual(codes.shape, (36, 512))
            register(record, rgb, codes, self.digest)
            with self.assertRaises(FileExistsError):
                register(record, rgb, codes, self.digest)
            with self.assertRaises(ValueError):
                verify(record, rgb, codes, "different-checkpoint")
            same = verify(record, rgb, codes, self.digest)
            self.assertTrue(same["accepted"])
            self.assertEqual((same["bits"], same["channel_gap"]), (512, 0))
            for img, expected in [(np.rot90(rgb).copy(), True), (self.other, False)]:
                result = verify(record, img, fingerprint(img, self.model), self.digest)
                self.assertEqual(result["accepted"], expected, result)
            flat = np.zeros_like(rgb)
            empty = fingerprint(flat, self.model)
            self.assertIsNone(empty)
            with self.assertRaises(ValueError):
                register(Path(directory) / "flat.npz", flat, empty, self.digest)
            self.assertFalse(verify(record, flat, empty, self.digest)["accepted"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
