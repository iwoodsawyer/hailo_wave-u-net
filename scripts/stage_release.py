"""Stage only the exact quality-evaluated ONNX and HEF as GitHub release assets."""

import argparse
import json
import shutil
from pathlib import Path

from download_weights import ROOT, sha256


def verify_assets(directory: Path) -> list[Path]:
    model = json.loads((ROOT / "provenance" / "model.json").read_text(encoding="utf-8"))
    assets = [directory / item["filename"] for item in model["release_models"].values()]
    for path, item in zip(assets, model["release_models"].values(), strict=True):
        if sha256(path) != item["sha256"]:
            raise ValueError(f"Asset is not the measured selected model: {path}")
    expected_names = {p.name for p in assets} | {
        "model.json", "NOTICE.md", "Apache-2.0.txt", "CC-BY-4.0.txt",
    }
    sums = {}
    for line in (directory / "SHA256SUMS").read_text(encoding="utf-8").splitlines():
        digest, name = line.split("  ", 1)
        if name in sums or Path(name).name != name or name not in expected_names:
            raise ValueError(f"Invalid or unexpected checksum entry: {name}")
        sums[name] = digest
    if set(sums) != expected_names:
        raise ValueError("Release checksum list is incomplete")
    for name, digest in sums.items():
        if sha256(directory / name) != digest:
            raise ValueError(f"Release checksum mismatch: {name}")
    if json.loads((directory / "model.json").read_text(encoding="utf-8")) != model:
        raise ValueError("Staged model provenance differs from the repository")
    return [directory / name for name in sorted(expected_names | {"SHA256SUMS"})]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, default=ROOT / "build" / "waveunet.onnx")
    parser.add_argument("--hef", type=Path,
                        default=ROOT / "build" / "waveunet.hef")
    parser.add_argument("--output", type=Path, default=ROOT / "release-assets")
    parser.add_argument("--verify-only", action="store_true")
    args = parser.parse_args()
    if args.verify_only:
        print(f"Verified {len(verify_assets(args.output))} release assets")
        return
    if args.output.exists():
        parser.error("Staging directory must be new (or use --verify-only)")
    model_path = ROOT / "provenance" / "model.json"
    model = json.loads(model_path.read_text(encoding="utf-8"))
    for name, path in (("onnx", args.onnx), ("hef", args.hef)):
        if sha256(path) != model["release_models"][name]["sha256"]:
            raise ValueError(
                f"{name} differs from the measured release. Re-evaluate a rebuild before "
                "updating model provenance and published scores."
            )
    args.output.mkdir(parents=True)
    for name, path in (("onnx", args.onnx), ("hef", args.hef)):
        shutil.copyfile(path, args.output / model["release_models"][name]["filename"])
    for source in (model_path, ROOT / "NOTICE.md", ROOT / "licenses" / "Apache-2.0.txt",
                   ROOT / "licenses" / "CC-BY-4.0.txt"):
        shutil.copyfile(source, args.output / source.name)
    entries = [
        f"{sha256(path)}  {path.name}"
        for path in sorted(args.output.iterdir()) if path.is_file()
    ]
    (args.output / "SHA256SUMS").write_text("\n".join(entries) + "\n", encoding="utf-8")
    print(f"Staged and verified {len(verify_assets(args.output))} release assets")


if __name__ == "__main__":
    main()
