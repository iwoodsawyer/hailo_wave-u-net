"""Enhance a complete PCM16 WAV with the selected ONNX or HEF."""

import argparse
import json
from pathlib import Path

from download_weights import sha256
from evaluate_speech import HailoModel, OnnxModel, overlap_enhance
from prepare_audio import read_audio, write_audio


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--backend", choices=("onnx", "hailo"), required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-id")
    args = parser.parse_args()
    if not args.model.is_file() or not args.input.is_file():
        parser.error("Model and input WAV must exist")
    report_path = args.output.with_suffix(".json")
    if args.output.exists() or report_path.exists() or not args.output.parent.is_dir():
        parser.error("WAV/report outputs must be new and their parent directory must exist")
    waveform = read_audio(args.input)
    model = OnnxModel(args.model) if args.backend == "onnx" else HailoModel(
        args.model, args.device_id
    )
    with model:
        if model.samples != 16384:
            raise ValueError("Expected the selected 16,384-sample Wave-U-Net")
        enhanced = overlap_enhance(waveform, model.samples, model.predict)
    clipped = write_audio(args.output, enhanced)
    report = {
        "backend": args.backend, "model_sha256": sha256(args.model),
        "input_sha256": sha256(args.input), "output_sha256": sha256(args.output),
        "sample_rate": 16000, "samples": waveform.size,
        "aggregation": "50% overlap, periodic Hamming, summed without normalization",
        "pcm16_clipped_samples": clipped, "peak_normalization": False,
    }
    with report_path.open("x", encoding="utf-8") as target:
        json.dump(report, target, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
