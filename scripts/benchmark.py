"""Measure warmed inference latency on centered speech windows."""

import argparse
import hashlib
import importlib.metadata
import json
import platform
import time
from pathlib import Path

import numpy as np

from evaluate_speech import HailoModel, OnnxModel, read_audio


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--noisy-dir", type=Path, required=True)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--hef", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device-id")
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=10)
    args = parser.parse_args()
    models = {
        "onnx_cpu": ("onnx", args.onnx),
        "hailo_baseline": ("hailo", args.hef),
    }
    if not args.noisy_dir.is_dir() or not all(p.is_file() for _, p in models.values()):
        parser.error("Input directory and all model files must exist")
    if args.rounds < 1 or args.warmup < 1:
        parser.error("Rounds and warmup must be positive")
    if args.output.exists() or not args.output.parent.is_dir():
        parser.error("Output must be new and its parent directory must exist")

    files = sorted(args.noisy_dir.glob("*.wav"))
    if not files:
        raise ValueError("No WAV inputs found")
    audio_files = [read_audio(path) for path in files]
    results = {name: [] for name in models}
    window_samples = {}
    order = list(models)
    for round_index in range(args.rounds):
        run_order = order[round_index % len(order):] + order[:round_index % len(order)]
        for name in run_order:
            backend, path = models[name]
            model = OnnxModel(path) if backend == "onnx" else HailoModel(path, args.device_id)
            timings = []
            with model:
                if name in window_samples and window_samples[name] != model.samples:
                    raise ValueError(f"Model window size changed between rounds: {name}")
                window_samples[name] = model.samples
                frames = []
                for path, audio in zip(files, audio_files):
                    if audio.size < model.samples:
                        raise ValueError(f"Audio is shorter than one model window: {path}")
                    start = (audio.size - model.samples) // 2
                    frames.append(audio[start:start + model.samples])
                for index in range(args.warmup):
                    output = np.asarray(model.predict(frames[index % len(frames)])).reshape(-1)
                    if output.shape != (model.samples,) or not np.isfinite(output).all():
                        raise ValueError(f"Invalid warmup output: {name}")
                for frame in frames:
                    start = time.perf_counter_ns()
                    prediction = model.predict(frame)
                    elapsed_ns = time.perf_counter_ns() - start
                    output = np.asarray(prediction).reshape(-1)
                    if output.shape != (model.samples,) or not np.isfinite(output).all() or elapsed_ns <= 0:
                        raise ValueError(f"Invalid timed inference: {name}")
                    timings.append(elapsed_ns / 1e6)
            results[name].append(timings)
            print(f"Completed {name}, round {round_index + 1}/{args.rounds}", flush=True)

    summary = {}
    for name, (backend, path) in models.items():
        values = np.asarray(results[name], dtype=np.float64).reshape(-1)
        summary[name] = {
            "model_file": str(path),
            "model_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "backend": backend,
            "window_samples": window_samples[name],
            "window_seconds": window_samples[name] / 16000,
            "samples": len(values),
            "mean_ms": float(np.mean(values)),
            "median_ms": float(np.median(values)),
            "p95_ms": float(np.percentile(values, 95)),
            "min_ms": float(np.min(values)),
            "max_ms": float(np.max(values)),
            "round_mean_ms": [float(np.mean(round_times)) for round_times in results[name]],
            "latencies_ms_by_round": results[name],
        }
    report = {
        "description": "Python single-window model.predict wall time; input/output copies and HailoRT float conversion included",
        "exclusions": "Model loading and configuration, WAV I/O, resampling, overlap-add, and speech metrics",
        "sampling_rate": 16000,
        "input_files": [path.name for path in files],
        "input_selection": "Center frame of each noisy validation WAV; preloaded audio, with frame length set by each model",
        "rounds": args.rounds,
        "warmup_inferences_per_model_per_round": args.warmup,
        "order": "Rotated sequentially between rounds; no concurrent model inference",
        "onnx_provider": "CPUExecutionProvider, intra_op_num_threads=2",
        "onnxruntime_version": importlib.metadata.version("onnxruntime"),
        "hailort_version": importlib.metadata.version("hailort"),
        "platform": platform.platform(),
        "processor": platform.processor(),
        "device_id": args.device_id,
        "models": summary,
    }
    if len(set(window_samples.values())) == 1:
        report["window_samples"] = next(iter(window_samples.values()))
        report["window_seconds"] = report["window_samples"] / 16000
    with args.output.open("x", encoding="utf-8") as output:
        json.dump(report, output, indent=2, allow_nan=False)
        output.write("\n")
    print(json.dumps({name: {k: v for k, v in data.items() if k != "latencies_ms_by_round"}
                      for name, data in summary.items()}, indent=2), flush=True)


if __name__ == "__main__":
    main()
