import unittest
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from evaluate_speech import overlap_enhance


class OverlapEnhanceTests(unittest.TestCase):
    def test_matches_upstream_padding_and_fold(self):
        for length in (32, 33, 47, 64):
            samples = 32
            waveform = np.random.default_rng(length).normal(size=length).astype(np.float32)
            actual = overlap_enhance(waveform, samples, lambda frame: frame)
            np.testing.assert_allclose(actual, 1.08 * waveform, rtol=1e-7, atol=1e-7)

    def test_short_audio_has_no_uncovered_samples(self):
        actual = overlap_enhance(np.ones(7, dtype=np.float32), 32, lambda frame: frame)
        np.testing.assert_allclose(actual, np.full(7, 1.08), atol=1e-7)


if __name__ == "__main__":
    unittest.main()
