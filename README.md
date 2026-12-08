# Wave-U-Net speech enhancement on Hailo-10H

Standalone conversion and inference for the pretrained **Mayavoz Wave-U-Net**:
mono 16 kHz noisy speech in, one enhanced waveform out. No Conv-TasNet,
Demucs, DCCRN, speaker separation, retraining or host/model partitioning.

The selected HEF uses **DFC 5.5.0**, optimization level 1, fixed **80-window
calibration**, and 16-bit activations/weights at **conv17, conv19 and conv20**.
Other compute layers retain compiler-selected precision. The full network
executes on Hailo; WAV processing and overlap-add run on the host.

## Measured quality

Mean over all **824 Valentini VoiceBank-DEMAND test utterances**:

| Signal | STOI | Wideband PESQ |
| --- | ---: | ---: |
| Noisy input | 0.921089 | 1.966752 |
| ONNX CPU | 0.933536 | 2.627330 |
| Selected Hailo-10H HEF | 0.929932 | **2.462619** |

Warmed inference averages **40.14 ms** per 1.024-second Hailo window
(ONNX CPU: 34.45 ms on the measured host). These are not end-to-end times.
See [results and limitations](RESULTS.md), [raw reports](reports/) and
[before/after recordings](audio/README.md).

## Release assets, not Git blobs

The two model binaries belong in **GitHub Releases**, not the Git history:

| Release file | SHA-256 |
| --- | --- |
| `waveunet.onnx` | `59beeed2e854f208bacccc204906c42b27d1678f3946cc1a6a86e4669f8c6e62` |
| `waveunet.hef` | `9975c550fb25b1f0a3145950133790ee16ce5d6fca24d87b1a27c43c4bb6ccec` |

Both use the same short, lowercase architecture name, following Hailo Model
Zoo naming style. This is a community conversion, not an official Model Zoo
entry. Precision, input size and build settings are recorded in provenance
rather than encoded in the release filename.

Download all release assets into `release-assets/`, for example with GitHub CLI
(replace the repository and tag with your published values):

```powershell
gh release download v1.0.0 --repo OWNER/hailo_wave-u-net --dir release-assets
python scripts\stage_release.py --verify-only
```

`release-assets/`, weights, calibration arrays, HARs, build outputs and caches
are ignored by Git. Listening examples, attribution, provenance, source and
metric records are included in Git. No Hailo SDK/runtime is bundled.

## Run speech enhancement

Use Python 3.12 with [inference dependencies](requirements-inference.txt).
The measured runtime was HailoRT/firmware **5.5.0**. Install HailoRT and its
matching Python wheel separately from Hailo when using the HEF.

```powershell
python -m pip install -r requirements-inference.txt
python scripts\enhance.py --backend onnx `
  --model release-assets\waveunet.onnx `
  --input audio\p232_001\noisy.wav --output enhanced-onnx.wav

hailortcli scan
python scripts\enhance.py --backend hailo `
  --model release-assets\waveunet.hef `
  --input audio\p232_001\noisy.wav --output enhanced-hailo.wav `
  --device-id "DEVICE_ID_FROM_SCAN"
```

Run commands from this folder. On Linux replace command path separators with
`/`. Windows defaults to `C:\Program Files\HailoRT\bin`; set
`HAILORT_DLL_DIR` if your runtime is elsewhere. Device IDs can change.

Input must be uncompressed PCM16 WAV. Audio is downmixed to mono and resampled
to 16 kHz when necessary. Output is mono 16 kHz PCM16 without peak normalization;
the accompanying JSON reports PCM16 clipping and model/input/output hashes.
Outputs must be new. HailoRT FLOAT32 host streams handle quantization;
do not manually cast normalized speech samples to uint8/uint16.

Full-recording inference uses 16,384-sample windows, 50% overlap and periodic
Hamming summed overlap-add **without normalization**, matching the measured
pipeline. The Hamming sum is 1.08; changing it changes the reported results.
This is offline windowed inference, not a low-latency causal streaming model.

## Recreate ONNX from the original weights

Use a **separate export environment**, not the DFC environment.
The verified export environment was Python 3.14.9, with versions recorded in
[requirements-export.txt](requirements-export.txt).

```powershell
python -m pip install -r requirements-export.txt
python scripts\rebuild.py onnx
```

This downloads the pinned checkpoint, verifies SHA-256, loads all network
tensors strictly using restricted checkpoint loading, and writes
`build/waveunet.onnx` plus its native/ONNX parity report.
The source reference is checksum-verified too. Export includes silence, noise
and tone checks; `export_onnx.py --test-wav PATH` additionally checks speech.

Conv1d/BatchNorm1d become height-axis 2D operations, fixed identity depthwise
convolutions implement decimation, and bilinear resizing preserves native
linear interpolation. No network stage or weights are discarded.

## Recreate calibration, quantize and compile HEF

Use **Linux/WSL and a separately licensed DFC 5.5.0 environment**.
Do not install the export/inference requirements into that environment or
upgrade DFC's pinned dependencies. Python 3.12 was used for DFC.
The accelerator is not required for compilation.

In the activated DFC environment, from this folder:

```bash
python scripts/rebuild.py hef --onnx build/waveunet.onnx
```

Alternatively use `--onnx release-assets/waveunet.onnx` to compile the
released ONNX. The script runs these stages sequentially:

1. Download **40 checksum-pinned noisy training WAVs** and recreate the exact
   80 crops in their original order: float32 `(80, 16384, 1, 1)`, key `noisy`.
2. Verify the calibration sample-content hash against
   [calibration provenance](provenance/calibration.json).
3. Parse for `hailo10h`, preserving network name `waveunet`.
4. Quantize at level 1, compression 0, batch size 1, calibration count 80;
   disable `ew_add_fusing`, retain default bias correction, and apply
   [the selected precision script](scripts/conv17-conv19-conv20-a16w16.alls).
5. Compile and save `build/waveunet.hef`.

All stages refuse existing outputs. To use already downloaded original source
WAVs, pass `--source-dir PATH`. No test audio is used for calibration.
For individual steps, see `--help` for
[calibration](scripts/prepare_calibration.py),
[parsing](scripts/parse_onnx.py),
[quantization](scripts/quantize.py) and [compilation](scripts/compile_hef.py).

Builds use bounded thread counts and the original 21 GiB Linux data-segment
limit; that limit is not total RSS or GPU memory. Adequate host/GPU resources
are still needed. Run compiler jobs sequentially on shared hosts.

**Reproducible recipe does not guarantee byte-identical compiler artifacts or
identical accuracy.** Compiler scheduling/optimization and dependency/platform
differences can change results. Re-evaluate rebuilt models on hardware.
Release staging deliberately rejects binaries whose hashes differ from the
measured release; update provenance and results only after fresh validation.

## Reproduce quality evaluation and timing

Install [metric dependencies](requirements-metrics.txt) in the inference
environment. Check the PESQ licensing note in [NOTICE.md](NOTICE.md).
Download/extract the paired test archives referenced in
[test-dataset.json](provenance/test-dataset.json), verify their SHA-256, and keep
the original matching filenames. Only two attributed listening examples are
included; full dataset archives are not bundled.

```powershell
python -m pip install -r requirements-metrics.txt
python scripts\evaluate_speech.py --backend onnx `
  --model release-assets\waveunet.onnx `
  --clean-dir DATA\clean_testset_wav --noisy-dir DATA\noisy_testset_wav `
  --output reports\new-test-onnx.json
python scripts\evaluate_speech.py --backend hailo `
  --model release-assets\waveunet.hef `
  --clean-dir DATA\clean_testset_wav --noisy-dir DATA\noisy_testset_wav `
  --device-id "DEVICE_ID_FROM_SCAN" --output reports\new-test-hailo.json
python scripts\benchmark.py --onnx release-assets\waveunet.onnx `
  --hef release-assets\waveunet.hef `
  --noisy-dir DATA\confirmation-noisy --device-id "DEVICE_ID_FROM_SCAN" `
  --output reports\new-timing.json
```

Evaluation checks identical clean/noisy file sets and alignment, then writes
utterance-level records and mean standard STOI / wideband PESQ with clean audio
as reference. To recreate the original timing panel, use the 80 filenames in
[confirmation provenance](provenance/confirmation-validation.json).
The packaged benchmark is a two-model extract of a seven-model run; a new
two-model run may have different timing.

## Prepare and publish a GitHub release

The prepared local folder already has the measured binaries in ignored
`release-assets/`. No remote repository or release is created automatically.
To stage the same measured binaries again from another location:

```powershell
python scripts\stage_release.py --onnx PATH\waveunet.onnx `
  --hef PATH\waveunet.hef
```

Create a GitHub repository, commit this folder's non-ignored files, and push a
tag such as `v1.0.0`. After authenticating GitHub CLI:

```powershell
python scripts\publish_release.py --repo OWNER/hailo_wave-u-net --tag v1.0.0
```

This verifies the exact models and all checksums, requires the remote tag to
exist, and creates a **draft** release with ONNX, HEF, hashes, provenance,
attribution and weight/audio licenses. Review it before publishing.
It does not push code, create tags or upload weights/datasets.

## Tests and provenance

Runtime environment:
`python -m unittest discover -s tests -p test_packaging.py` and
`python -m unittest discover -s tests -p test_evaluate_speech.py`.
Export environment:
`python -m unittest discover -s tests -p test_export.py`.

Original weights, source revisions, model contracts and hashes:
[model.json](provenance/model.json).
Dataset references: [calibration](provenance/calibration.json),
[validation](provenance/validation.json),
[confirmation](provenance/confirmation-validation.json) and
[test](provenance/test-dataset.json).
Code: [MIT](LICENSE); upstream reference: [MIT](scripts/reference/LICENSE.mayavoz);
converted weights/models: [Apache-2.0](licenses/Apache-2.0.txt);
audio: [CC BY 4.0](licenses/CC-BY-4.0.txt).
See [NOTICE.md](NOTICE.md) for attribution and external software terms.
The [packaging verification report](reports/reproduction-checks.json) records
the byte-identical ONNX/calibration recreation, focused tests and fresh Hailo
demo inference. The existing HEF was not recompiled during packaging.
