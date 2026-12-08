"""Parse a fixed-shape Wave-U-Net ONNX using licensed DFC 5.5.0."""

import argparse
from pathlib import Path
import resource

from hailo_sdk_client import ClientRunner


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--network-name", default="waveunet")
    parser.add_argument("--memory-limit-gib", type=int, default=21)
    args = parser.parse_args()
    output = args.output or args.onnx.with_suffix(".har")
    if not args.onnx.is_file() or output.exists():
        parser.error("ONNX input must exist and HAR output must be new")
    if args.memory_limit_gib < 1:
        parser.error("Memory limit must be positive")
    limit = args.memory_limit_gib * 1024 ** 3
    resource.setrlimit(resource.RLIMIT_DATA, (limit, limit))
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    runner = ClientRunner(hw_arch="hailo10h")
    runner.translate_onnx_model(str(args.onnx), args.network_name)
    runner.save_har(str(output))
    print("PARSED HAR SAVED", output, flush=True)


if __name__ == "__main__":
    main()
