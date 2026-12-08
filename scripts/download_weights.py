"""Download only the pinned, checksum-verified pretrained Wave-U-Net weights."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from urllib.request import urlopen


ROOT = Path(__file__).resolve().parents[1]


def sha256(path: Path) -> str:
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def download_verified(url: str, destination: Path, expected: str) -> Path:
    if destination.exists():
        if sha256(destination) != expected:
            raise ValueError(f"Cached file checksum mismatch: {destination}")
        return destination
    destination.parent.mkdir(parents=True, exist_ok=True)
    partial = destination.with_name(destination.name + ".part")
    if partial.exists():
        raise FileExistsError(f"Remove or inspect the incomplete download: {partial}")
    target = partial.open("xb")
    try:
        with target, urlopen(url, timeout=120) as source:
            shutil.copyfileobj(source, target)
        if sha256(partial) != expected:
            raise ValueError(f"Downloaded file checksum mismatch: {url}")
        # Exclusive creation also protects against another download finishing first.
        with partial.open("rb") as source, destination.open("xb") as target:
            shutil.copyfileobj(source, target)
    finally:
        partial.unlink(missing_ok=True)
    return destination


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=ROOT / ".cache" / "pytorch_model.ckpt")
    args = parser.parse_args()
    model = json.loads((ROOT / "provenance" / "model.json").read_text(encoding="utf-8"))
    download_verified(model["weights"]["url"], args.output, model["weights"]["sha256"])
    print(f"Verified checkpoint: {args.output}")


if __name__ == "__main__":
    main()
