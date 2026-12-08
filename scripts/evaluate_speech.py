"""Evaluate full paired utterances with STOI and wideband PESQ."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

import numpy as np
import onnxruntime as ort
from scipy.signal import get_window

from prepare_audio import read_audio


def overlap_enhance(waveform, samples, predict):
    """Apply the Mayavoz periodic-Hamming overlap-add convention."""
    if waveform.ndim != 1 or waveform.size == 0 or samples < 2 or samples % 2:
        raise ValueError("Expected nonempty mono audio and an even window size")
    hop = samples // 2
    window = get_window("hamming", samples).astype(np.float64)
    result = np.zeros(waveform.size, dtype=np.float64)
    for start in range(-samples, waveform.size + 1, hop):
        begin, end = max(0, start), min(waveform.size, start + samples)
        if begin >= end:
            continue
        frame = np.zeros(samples, dtype=np.float32)
        frame[begin - start:end - start] = waveform[begin:end]
        prediction = np.asarray(predict(frame)).reshape(-1)
        if prediction.shape != (samples,) or not np.isfinite(prediction).all():
            raise ValueError("Inference returned an invalid waveform")
        result[begin:end] += prediction[begin - start:end - start] * window[
            begin - start:end - start
        ]
    return result


class OnnxModel:
    def __init__(self, path):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 2
        self.session = ort.InferenceSession(
            str(path), sess_options=options, providers=["CPUExecutionProvider"]
        )
        inputs, outputs = self.session.get_inputs(), self.session.get_outputs()
        if len(inputs) != 1 or len(outputs) != 1:
            raise ValueError("Expected one ONNX input and output")
        self.name = inputs[0].name
        self.shape = tuple(inputs[0].shape)
        if not all(isinstance(n, int) and n > 0 for n in self.shape):
            raise ValueError(f"Expected fixed ONNX input shape, got {self.shape}")
        self.samples = int(np.prod(self.shape))

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return None

    def predict(self, frame):
        return self.session.run(None, {self.name: frame.reshape(self.shape)})[0]


class HailoModel:
    def __init__(self, path, device_id):
        self.path = path
        self.device_id = device_id

    def __enter__(self):
        from contextlib import ExitStack

        self.stack = ExitStack()
        try:
            if os.name == "nt":
                self.stack.enter_context(os.add_dll_directory(
                    os.environ.get("HAILORT_DLL_DIR", r"C:\Program Files\HailoRT\bin")
                ))
            from hailo_platform import FormatType, VDevice

            ids = [self.device_id] if self.device_id else None
            device = self.stack.enter_context(VDevice(device_ids=ids))
            model = device.create_infer_model(str(self.path))
            if len(model.inputs) != 1 or len(model.outputs) != 1:
                raise ValueError("Expected one Hailo input and output")
            model.inputs[0].set_format_type(FormatType.FLOAT32)
            model.outputs[0].set_format_type(FormatType.FLOAT32)
            input_shape = tuple(model.inputs[0].shape)
            output_shape = tuple(model.outputs[0].shape)
            self.samples = int(np.prod(input_shape))
            if int(np.prod(output_shape)) != self.samples:
                raise ValueError("Input and output frame sizes differ")
            self.input = np.empty(input_shape, dtype=np.float32)
            self.output = np.empty(output_shape, dtype=np.float32)
            self.configured = self.stack.enter_context(model.configure())
            self.bindings = self.configured.create_bindings(
                input_buffers={model.inputs[0].name: self.input},
                output_buffers={model.outputs[0].name: self.output},
            )
            return self
        except Exception:
            self.stack.close()
            raise

    def __exit__(self, *exc):
        return self.stack.__exit__(*exc)

    def predict(self, frame):
        self.input[...] = frame.reshape(self.input.shape)
        self.configured.run([self.bindings], timeout=60000)
        return self.output.copy()


def metrics(clean, estimate):
    from pesq import pesq
    from pystoi import stoi

    if clean.shape != estimate.shape or not np.isfinite(estimate).all():
        raise ValueError("Enhanced audio must be finite and aligned with clean audio")
    values = {
        "stoi": float(stoi(clean, estimate, 16000, extended=False)),
        "pesq_wb": float(pesq(16000, clean, estimate, "wb")),
    }
    if not all(np.isfinite(value) for value in values.values()):
        raise ValueError("Speech metric returned a nonfinite value")
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clean-dir", required=True, type=Path)
    parser.add_argument("--noisy-dir", required=True, type=Path)
    parser.add_argument("--model", required=True, type=Path)
    parser.add_argument("--backend", required=True, choices=("onnx", "hailo"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--device-id")
    parser.add_argument("--limit", type=int)
    parser.add_argument("--dataset-label", default="paired WAV directories")
    args = parser.parse_args()
    if not args.clean_dir.is_dir() or not args.noisy_dir.is_dir() or not args.model.is_file():
        parser.error("Both audio directories and the model must exist")
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    records_path = args.output.with_suffix(".records.jsonl")
    if args.output.exists() or records_path.exists() or not args.output.parent.is_dir():
        parser.error("Output and records must be new and their parent directory must exist")
    clean_files = {p.name: p for p in args.clean_dir.glob("*.wav")}
    noisy_files = {p.name: p for p in args.noisy_dir.glob("*.wav")}
    if not clean_files or clean_files.keys() != noisy_files.keys():
        raise ValueError("Clean/noisy WAV names do not form identical nonempty sets")
    names = sorted(clean_files)
    total_files = len(names)
    if args.limit is not None:
        names = names[:args.limit]

    start = time.monotonic()
    results = []
    model = OnnxModel(args.model) if args.backend == "onnx" else HailoModel(
        args.model, args.device_id
    )
    with model, records_path.open("x", encoding="utf-8") as records:
        for index, name in enumerate(names, 1):
            clean, noisy = read_audio(clean_files[name]), read_audio(noisy_files[name])
            if clean.shape != noisy.shape:
                raise ValueError(f"Clean/noisy audio is not aligned: {name}")
            try:
                enhanced = overlap_enhance(noisy, model.samples, model.predict)
                row = {"file": name, "noisy": metrics(clean, noisy),
                       "enhanced": metrics(clean, enhanced)}
            except Exception as error:
                raise RuntimeError(f"Failed evaluating {name}: {error}") from error
            records.write(json.dumps(row, allow_nan=False) + "\n")
            records.flush()
            results.append(row)
            if index % 10 == 0 or index == len(names):
                print(f"{args.backend}: {index}/{len(names)} files", flush=True)
    report = {
        "dataset": args.dataset_label,
        "backend": args.backend,
        "model_sha256": hashlib.sha256(args.model.read_bytes()).hexdigest(),
        "model_file": str(args.model),
        "sampling_rate": 16000,
        "window_samples": model.samples,
        "aggregation": "50% overlap, periodic Hamming, summed without normalization",
        "metric": "utterance mean; pystoi standard and wideband PESQ, clean as reference",
        "evaluated_files": len(results),
        "available_files": total_files,
        "complete_input_directory": len(results) == total_files,
        "metric_versions": {
            "pystoi": importlib.metadata.version("pystoi"),
            "pesq": importlib.metadata.version("pesq"),
        },
        "noisy": {key: float(np.mean([row["noisy"][key] for row in results]))
                  for key in ("stoi", "pesq_wb")},
        "enhanced": {key: float(np.mean([row["enhanced"][key] for row in results]))
                     for key in ("stoi", "pesq_wb")},
        "seconds": time.monotonic() - start,
        "comparison_caveat": (
            "Published Mayavoz scores use its own test segmentation, model durations, "
            "resampling and metric call order; these full-utterance scores are not an exact reproduction."
        ),
    }
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
