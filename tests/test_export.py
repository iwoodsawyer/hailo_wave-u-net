import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from export_onnx import SpatialWaveUnet, reference_model


class SpatialWaveUnetTests(unittest.TestCase):
    def test_transformation_preserves_native_interpolation_and_skip_connections(self):
        torch.manual_seed(17)
        native = reference_model(depth=2, channels=4)
        converted = SpatialWaveUnet(native)
        waveform = torch.randn(1, 1, 32) * 0.1
        with torch.no_grad():
            expected = native(waveform)
            actual = converted(waveform.unsqueeze(-1)).squeeze(-1)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_rejects_window_incompatible_with_downsampling(self):
        converted = SpatialWaveUnet(reference_model(depth=2, channels=4))
        with self.assertRaisesRegex(ValueError, "divisible"):
            converted(torch.zeros(1, 1, 31, 1))


if __name__ == "__main__":
    unittest.main()
