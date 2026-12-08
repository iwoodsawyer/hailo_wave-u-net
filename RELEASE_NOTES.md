# Wave-U-Net speech enhancement for Hailo-10H

Selected Mayavoz Wave-U-Net conversion, DFC 5.5.0, level 1, fixed 80-window
calibration, 16-bit conv17+conv19+conv20. Mono 16 kHz, 16,384-sample window.

| Full-test mean, 824 Valentini utterances | STOI | Wideband PESQ |
| --- | ---: | ---: |
| Noisy | 0.921089 | 1.966752 |
| ONNX CPU | 0.933536 | 2.627330 |
| Hailo-10H | 0.929932 | 2.462619 |

Measured Hailo inference: 40.14 ms per 1.024-second window, excluding
pre/post-processing. See repository results for protocol and limitations.
These are not independent certification or an exact reproduction of the
published Mayavoz metrics.

Assets:
- `waveunet.onnx`: FP32 reference.
- `waveunet.hef`: hardware-tested Hailo-10H model.
- `SHA256SUMS` and `model.json`: integrity and pinned source/weight provenance.
- `NOTICE.md`, `Apache-2.0.txt`, `CC-BY-4.0.txt`: attribution/licenses.

Source includes calibration, ONNX export, quantization/compilation, inference
and evaluation scripts, raw metric records and before/after audio examples.
Weights are derived from the Apache-2.0 Mayavoz checkpoint; example audio is
CC BY 4.0. HailoRT/firmware 5.5.0 and the matching Python binding are separately
required for hardware inference; no Hailo SDK or full dataset archives are bundled.
