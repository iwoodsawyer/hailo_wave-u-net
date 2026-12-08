"""Recreate ONNX or calibrate, quantize and compile the selected Hailo-10H model."""

import argparse
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys

from download_weights import ROOT


def run(script: str, *arguments: str) -> None:
    command = [sys.executable, str(ROOT / "scripts" / script), *arguments]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("onnx", "hef"))
    parser.add_argument("--onnx", type=Path, default=ROOT / "build" / "waveunet.onnx")
    parser.add_argument("--source-dir", type=Path,
                        help="Optional verified local calibration WAV directory")
    args = parser.parse_args()
    build = ROOT / "build"
    if args.stage == "onnx":
        if args.onnx.exists() or args.onnx.with_suffix(".export.json").exists():
            parser.error("ONNX and export report must be new")
        checkpoint = ROOT / ".cache" / "pytorch_model.ckpt"
        run("download_weights.py", "--output", str(checkpoint))
        run("export_onnx.py", "--checkpoint", str(checkpoint), "--output", str(args.onnx))
        return
    if os.name == "nt":
        parser.error("DFC compilation runs on Linux/WSL, not native Windows")
    if importlib.metadata.version("hailo-dataflow-compiler") != "5.5.0":
        parser.error("Use a separately licensed DFC 5.5.0 environment")
    if not args.onnx.is_file():
        parser.error("--onnx must identify the exported fixed-window Wave-U-Net")
    calibration = build / "calibration.npz"
    parsed = build / "waveunet.har"
    quantized = build / "waveunet_quantized.har"
    hef = build / "waveunet.hef"
    if any(p.exists() for p in (calibration, parsed, quantized, hef)):
        parser.error("Calibration/HAR/HEF outputs in build must all be new")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                 "TF_NUM_INTRAOP_THREADS", "TF_NUM_INTEROP_THREADS"):
        os.environ[name] = "2"
    calibration_args = ["--output", str(calibration)]
    if args.source_dir is not None:
        calibration_args += ["--source-dir", str(args.source_dir)]
    run("prepare_calibration.py", *calibration_args)
    run("parse_onnx.py", str(args.onnx), "--output", str(parsed))
    run("quantize.py", str(parsed), str(calibration), str(quantized),
        "--optimization-level", "1", "--batch-size", "1",
        "--extra-model-script", str(ROOT / "scripts" / "conv17-conv19-conv20-a16w16.alls"))
    run("compile_hef.py", str(quantized), str(hef))


if __name__ == "__main__":
    main()
