"""Export the pinned pretrained Mayavoz Wave-U-Net without training dependencies."""

import argparse
import ast
import copy
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort
import torch
from omegaconf.base import ContainerMetadata, Metadata
from omegaconf.listconfig import ListConfig
from omegaconf.nodes import AnyNode
from torch import nn
from torch.nn import functional as F
from torch.torch_version import TorchVersion


ROOT = Path(__file__).resolve().parent
CHECKPOINT_SHA256 = "66cdd3a498c3b759dfe70e4d04b4783b8d326b641d554e4bb27b8e2b3bb8465d"
REFERENCE_SHA256 = "d66a811a708b228a98b7f45ff250574d70b5a35621584ab17fc05db7249b43b8"


def reference_model(depth: int = 9, channels: int = 24) -> nn.Module:
    source = ROOT / "reference" / "waveunet.py"
    if hashlib.sha256(source.read_bytes()).hexdigest() != REFERENCE_SHA256:
        raise ValueError("Reference source checksum differs from the reviewed pinned source")
    tree = ast.parse(source.read_text(encoding="utf-8"))
    tree.body = [
        node for node in tree.body
        if not (isinstance(node, ast.ImportFrom) and node.module.startswith("mayavoz."))
    ]
    model_class = next(
        node for node in tree.body
        if isinstance(node, ast.ClassDef) and node.name == "WaveUnet"
    )
    model_class.bases = [ast.parse("nn.Module", mode="eval").body]
    constructor = next(
        node for node in model_class.body
        if isinstance(node, ast.FunctionDef) and node.name == "__init__"
    )
    start = next(
        index for index, node in enumerate(constructor.body)
        if isinstance(node, ast.Assign)
        and isinstance(node.targets[0], ast.Attribute)
        and node.targets[0].attr == "encoders"
    )
    # Exclude Lightning/dataset initialization, retaining native layers and forward.
    constructor.body = ast.parse("super().__init__()").body + constructor.body[start:]
    tree.body.insert(0, ast.ImportFrom(module="__future__", names=[
        ast.alias(name="annotations")
    ], level=0))
    namespace = {"__name__": "mayavoz_inference_reference"}
    exec(compile(ast.fix_missing_locations(tree), str(source), "exec"), namespace)
    return namespace["WaveUnet"](depth=depth, initial_output_channels=channels).eval()


def read_checkpoint(checkpoint: Path, expected_sha256: str) -> dict[str, Any]:
    if hashlib.sha256(checkpoint.read_bytes()).hexdigest() != expected_sha256:
        raise ValueError("Pretrained checkpoint checksum mismatch")
    safe_metadata = [
        AnyNode, Metadata, ContainerMetadata, ListConfig, TorchVersion,
        dict, int, list, defaultdict, Any,
    ]
    with torch.serialization.safe_globals(safe_metadata):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    return saved


def load_pretrained(checkpoint: Path) -> nn.Module:
    saved = read_checkpoint(checkpoint, CHECKPOINT_SHA256)
    parameters = saved["hyper_parameters"]
    if parameters["sampling_rate"] != 16000 or parameters["num_channels"] != 1:
        raise ValueError("Checkpoint is not the expected mono 16 kHz enhancement model")
    if saved["mayavoz"]["architecture"]["class"] != "WaveUnet":
        raise ValueError("Checkpoint architecture is not WaveUnet")
    channels = saved["state_dict"]["encoders.0.encoder.0.weight"].shape[0]
    model = reference_model(depth=parameters["depth"], channels=channels)
    model.load_state_dict(saved["state_dict"], strict=True)
    return model


def convert_layers(module: nn.Module) -> None:
    for name, child in tuple(module.named_children()):
        if isinstance(child, nn.Conv1d):
            converted = nn.Conv2d(
                child.in_channels, child.out_channels,
                kernel_size=(child.kernel_size[0], 1),
                stride=(child.stride[0], 1),
                padding=(child.padding[0], 0),
                dilation=(child.dilation[0], 1),
                groups=child.groups, bias=child.bias is not None,
            )
            with torch.no_grad():
                converted.weight.copy_(child.weight.unsqueeze(-1))
                if child.bias is not None:
                    converted.bias.copy_(child.bias)
            setattr(module, name, converted)
        elif isinstance(child, nn.BatchNorm1d):
            converted = nn.BatchNorm2d(
                child.num_features, eps=child.eps, momentum=child.momentum,
                affine=child.affine, track_running_stats=child.track_running_stats,
            )
            converted.load_state_dict(child.state_dict(), strict=True)
            converted.eval()
            setattr(module, name, converted)
        else:
            convert_layers(child)


class SpatialWaveUnet(nn.Module):
    def __init__(self, native: nn.Module):
        super().__init__()
        self.model = copy.deepcopy(native)
        convert_layers(self.model)
        self.decimators = nn.ModuleList()
        for encoder in self.model.encoders:
            channels = encoder.encoder[0].out_channels
            decimator = nn.Conv2d(channels, channels, 1, stride=(2, 1),
                                  groups=channels, bias=False)
            with torch.no_grad():
                decimator.weight.fill_(1)
            self.decimators.append(decimator)
        self.eval()

    def forward(self, waveform: torch.Tensor) -> torch.Tensor:
        if waveform.shape[2] % (2 ** len(self.model.encoders)) != 0:
            raise ValueError("Fixed window must be divisible by every downsampling stage")
        shortcuts = []
        out = waveform
        for encoder, decimator in zip(self.model.encoders, self.decimators, strict=True):
            out = encoder(out)
            shortcuts.insert(0, out)
            out = decimator(out)
        out = self.model.bottleneck(out)
        for decoder, shortcut in zip(self.model.decoders, shortcuts, strict=True):
            out = F.interpolate(
                out, scale_factor=(2, 1), mode="bilinear", align_corners=False
            )
            out = decoder(torch.cat([out, shortcut], dim=1))
        return self.model.final(torch.cat([out, waveform], dim=1))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path,
                        default=ROOT.parent / ".cache" / "pytorch_model.ckpt")
    parser.add_argument("--samples", type=int, default=16384)
    parser.add_argument("--output", type=Path,
                        default=ROOT.parent / "build" / "waveunet.onnx")
    parser.add_argument("--test-wav", type=Path)
    args = parser.parse_args()
    if args.samples < 512 or args.samples % 512:
        parser.error("--samples must be a positive multiple of 512")
    if args.output.exists() or args.output.with_suffix(".export.json").exists():
        parser.error("Refusing to overwrite exported model or verification report")
    torch.set_num_threads(2)
    native = load_pretrained(args.checkpoint)
    spatial = SpatialWaveUnet(native)
    generator = np.random.default_rng(2026)
    cases = {
        "silence": np.zeros(args.samples, dtype=np.float32),
        "noise": generator.normal(0, 0.1, args.samples).astype(np.float32),
        "tone": (0.1 * np.sin(2 * np.pi * 440 * np.arange(args.samples) / 16000)).astype(
            np.float32
        ),
    }
    if args.test_wav is not None:
        from prepare_audio import read_audio
        waveform = read_audio(args.test_wav)
        if waveform.size < args.samples:
            raise ValueError("Speech test WAV is shorter than the fixed input window")
        cases["speech"] = waveform[:args.samples]
    example = torch.from_numpy(cases["noise"].reshape(1, 1, args.samples, 1))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        torch.onnx.export(
            spatial, (example,), str(args.output), input_names=["noisy"],
            output_names=["enhanced"], opset_version=13, dynamo=False,
        )
    graph = onnx.load(str(args.output))
    onnx.checker.check_model(graph)
    session = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    checks = {}
    for name, waveform in cases.items():
        with torch.no_grad():
            expected = native(torch.from_numpy(waveform.reshape(1, 1, -1))).numpy()
            transformed = spatial(
                torch.from_numpy(waveform.reshape(1, 1, -1, 1))
            ).numpy().reshape(expected.shape)
        actual = session.run(None, {"noisy": waveform.reshape(1, 1, -1, 1)})[0]
        actual = actual.reshape(expected.shape)
        if not np.isfinite(actual).all():
            raise ValueError(f"Nonfinite ONNX result for {name}")
        np.testing.assert_allclose(transformed, expected, atol=3e-6, rtol=3e-5)
        np.testing.assert_allclose(actual, expected, atol=3e-6, rtol=3e-5)
        relative = float(np.linalg.norm(actual - expected) /
                         max(np.linalg.norm(expected), np.finfo(np.float32).tiny))
        if relative > 3e-5:
            raise ValueError(f"ONNX relative error {relative} exceeds 3e-5 for {name}")
        checks[name] = {
            "relative_error": relative,
            "max_absolute_error": float(np.max(np.abs(actual - expected))),
        }
    report = {
        "checkpoint_sha256": CHECKPOINT_SHA256,
        "reference_sha256": REFERENCE_SHA256,
        "input_shape": [1, 1, args.samples, 1],
        "output_shape": [1, 1, args.samples, 1],
        "sampling_rate": 16000, "native_forward_unchanged": True,
        "checks": checks, "hardware_execution_verified": False,
    }
    args.output.with_suffix(".export.json").write_text(
        json.dumps(report, indent=2), encoding="utf-8"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
