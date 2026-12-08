"""Recreate the selected model's exact 80 calibration windows from pinned WAVs."""

import argparse
import json
from pathlib import Path
import hashlib

import numpy as np

from download_weights import ROOT, download_verified, sha256
from prepare_audio import read_audio


def prepare(manifest: dict, source_dir: Path, output: Path, download: bool) -> dict:
    if output.exists():
        raise FileExistsError(f"Calibration output must be new: {output}")
    windows = []
    records = manifest["records"]
    if len(records) != 40 or len({row["file"] for row in records}) != 40:
        raise ValueError("Expected 40 distinct pinned calibration recordings")
    excluded = set(manifest["excluded_validation_and_test_speakers"])
    for row in records:
        if row["speaker"] in excluded:
            raise ValueError(f"Held-out speaker in calibration: {row['file']}")
        path = source_dir / row["file"]
        if download:
            download_verified(row["url"], path, row["sha256"])
        if sha256(path) != row["sha256"]:
            raise ValueError(f"Calibration WAV checksum mismatch: {path}")
        waveform = read_audio(path)
        starts = row["starts"]
        if len(starts) != 2 or starts != [0, waveform.size - 16384]:
            raise ValueError(f"Calibration crop boundaries differ: {path}")
        windows.extend(waveform[start:start + 16384] for start in starts)
    array = np.stack(windows).astype(np.float32).reshape(80, 16384, 1, 1)
    if not np.isfinite(array).all():
        raise ValueError("Calibration contains nonfinite samples")
    array_hash = hashlib.sha256(array.tobytes(order="C")).hexdigest()
    if array_hash != manifest["array_sha256"]:
        raise ValueError("Recreated calibration sample values/order differ from the selected build")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("xb") as target:
        np.savez_compressed(target, noisy=array)
    return {"windows": 80, "array_sha256": array_hash, "archive_sha256": sha256(output)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path,
                        help="Use verified local source WAVs instead of downloading")
    parser.add_argument("--output", type=Path, default=ROOT / "build" / "calibration.npz")
    args = parser.parse_args()
    manifest = json.loads((ROOT / "provenance" / "calibration.json").read_text(encoding="utf-8"))
    result = prepare(manifest, args.source_dir or ROOT / ".cache" / "calibration",
                     args.output, download=args.source_dir is None)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
