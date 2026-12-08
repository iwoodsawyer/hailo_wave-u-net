"""Calibrate and quantize a Wave-U-Net HAR for Hailo-10H."""

import argparse
from pathlib import Path
import resource

import numpy as np
from hailo_sdk_client import ClientRunner
from hailo_sdk_client.exposed_definitions import States


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("har", type=Path)
    parser.add_argument("calibration", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--batch-size", type=int, default=1)
    parser.add_argument("--optimization-level", type=int, choices=(0, 1, 2, 3, 4), default=0)
    parser.add_argument("--memory-limit-gib", type=int, default=21)
    parser.add_argument("--extra-model-script", type=Path,
                        help="Optional DFC quantization-stage model script")
    args = parser.parse_args()
    if not args.har.is_file() or not args.calibration.is_file():
        parser.error("HAR and calibration archive must exist")
    if args.extra_model_script is not None and not args.extra_model_script.is_file():
        parser.error(f"Model script does not exist: {args.extra_model_script}")
    if args.output.resolve() == args.har.resolve() or args.output.exists():
        parser.error("Quantized HAR output must be new and distinct from its input")
    if args.batch_size < 1 or args.memory_limit_gib < 1:
        parser.error("--batch-size and --memory-limit-gib must be positive")

    with np.load(args.calibration, allow_pickle=False) as archive:
        calibration = {name: archive[name] for name in archive.files}
    if not calibration:
        raise ValueError("Calibration archive is empty")
    if any(values.dtype != np.float32 or not np.isfinite(values).all()
           for values in calibration.values()):
        raise ValueError("Calibration inputs must be finite float32 arrays")
    sample_counts = {values.shape[0] for values in calibration.values()}
    if len(sample_counts) != 1:
        raise ValueError("Calibration inputs must have the same number of samples")
    sample_count = sample_counts.pop()
    if sample_count < 1:
        raise ValueError("Calibration archive contains no samples")

    limit = args.memory_limit_gib * 1024**3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    runner = ClientRunner(har=str(args.har))
    inputs = {name: layer for name, layer in runner.get_hn_dict()["layers"].items()
              if layer["type"] == "input_layer"}
    original_to_layer = {}
    for layer_name, layer in inputs.items():
        for original_name in layer["original_names"]:
            if original_name in original_to_layer:
                raise ValueError(f"Ambiguous original input name: {original_name}")
            original_to_layer[original_name] = layer_name
    if set(calibration) != set(original_to_layer):
        raise ValueError(
            f"Calibration names {sorted(calibration)} do not match ONNX inputs "
            f"{sorted(original_to_layer)}"
        )
    mapped_calibration = {}
    for original_name, layer_name in original_to_layer.items():
        values = calibration[original_name]
        layer = inputs[layer_name]
        expected = tuple(layer["output_shapes"][0][1:])
        if values.shape != (sample_count, *expected):
            raise ValueError(f"Invalid calibration shape for {original_name}: {values.shape}; expected "
                             f"({sample_count}, {', '.join(map(str, expected))})")
        mapped_calibration[layer_name] = values

    model_script = (
        f"model_optimization_config(calibration, batch_size={args.batch_size}, "
        f"calibset_size={sample_count})\n"
        f"model_optimization_flavor(optimization_level={args.optimization_level}, "
        f"compression_level=0, batch_size={args.batch_size})\n"
        "pre_quantization_optimization(ew_add_fusing, policy=disabled)\n"
    )
    if args.extra_model_script is not None:
        model_script += args.extra_model_script.read_text(encoding="utf-8") + "\n"
    runner.load_model_script(model_script)
    print("OPTIMIZING", args.har, "CALIBRATION SAMPLES", sample_count,
          "OPTIMIZATION LEVEL", args.optimization_level, flush=True)
    runner.optimize(mapped_calibration)
    if runner.state != States.QUANTIZED_MODEL:
        raise RuntimeError(f"Optimization did not produce a quantized model: {runner.state}")
    runner.save_har(str(args.output))
    verified = ClientRunner(har=str(args.output))
    if verified.state != States.QUANTIZED_MODEL:
        raise RuntimeError(f"Saved HAR is not quantized: {verified.state}")
    print("QUANTIZED HAR SAVED", args.output, flush=True)


if __name__ == "__main__":
    main()
