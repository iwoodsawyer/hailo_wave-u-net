import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from download_weights import download_verified, sha256
from prepare_audio import read_audio, write_audio
from prepare_calibration import prepare
import stage_release


class DownloadTests(unittest.TestCase):
    def test_checks_download_and_cached_weights(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "source", root / "cached"
            source.write_bytes(b"pinned weights")
            expected = sha256(source)
            download_verified(source.as_uri(), target, expected)
            self.assertEqual(target.read_bytes(), source.read_bytes())
            target.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "Cached file checksum mismatch"):
                download_verified(source.as_uri(), target, expected)

    def test_bad_download_never_becomes_a_cached_file(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            source, target = root / "source", root / "cached"
            source.write_bytes(b"wrong weights")
            with self.assertRaisesRegex(ValueError, "Downloaded file checksum mismatch"):
                download_verified(source.as_uri(), target, "0" * 64)
            self.assertFalse(target.exists())
            self.assertFalse(target.with_suffix(".part").exists())


class CalibrationTests(unittest.TestCase):
    def test_preserves_pinned_sample_order_and_rejects_modified_sources(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            records, windows = [], []
            for index in range(40):
                path = root / f"p{300 + index}_001.wav"
                write_audio(path, np.linspace(-0.2, 0.2, 16385, dtype=np.float32) + index / 1000)
                waveform = read_audio(path)
                windows.extend((waveform[:16384], waveform[1:]))
                records.append({
                    "file": path.name, "speaker": path.stem.split("_")[0],
                    "sha256": sha256(path), "starts": [0, 1],
                })
            expected = np.stack(windows).reshape(80, 16384, 1, 1)
            manifest = {
                "records": records, "excluded_validation_and_test_speakers": ["p232", "p257"],
                "array_sha256": hashlib.sha256(expected.tobytes()).hexdigest(),
            }
            output = root / "calibration.npz"
            prepare(manifest, root, output, download=False)
            with np.load(output, allow_pickle=False) as archive:
                np.testing.assert_array_equal(archive["noisy"], expected)
            (root / records[0]["file"]).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "WAV checksum mismatch"):
                prepare(manifest, root, root / "second.npz", download=False)


class ReleaseTests(unittest.TestCase):
    def test_rejects_tampered_models_even_with_rewritten_checksums(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "provenance").mkdir()
            assets = root / "release-assets"
            assets.mkdir()
            model = {"release_models": {}}
            for name in ("onnx", "hef"):
                path = assets / f"model.{name}"
                path.write_bytes(name.encode())
                model["release_models"][name] = {"filename": path.name, "sha256": sha256(path)}
            text = json.dumps(model)
            (root / "provenance" / "model.json").write_text(text)
            (assets / "model.json").write_text(text)
            for name in ("NOTICE.md", "Apache-2.0.txt", "CC-BY-4.0.txt"):
                (assets / name).write_text(name)

            def write_sums():
                paths = sorted(p for p in assets.iterdir() if p.name != "SHA256SUMS")
                (assets / "SHA256SUMS").write_text(
                    "".join(f"{sha256(p)}  {p.name}\n" for p in paths)
                )

            write_sums()
            with patch.object(stage_release, "ROOT", root):
                self.assertEqual(len(stage_release.verify_assets(assets)), 7)
                (assets / "model.hef").write_bytes(b"different model")
                write_sums()
                with self.assertRaisesRegex(ValueError, "not the measured selected model"):
                    stage_release.verify_assets(assets)


if __name__ == "__main__":
    unittest.main()
