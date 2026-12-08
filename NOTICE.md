# Attribution and third-party licenses

## Code and pretrained model

- **Mayavoz**, Shahul Es, source revision
  `7133670252c9e24dd55ea045791b310d83b73d1c`:
  <https://github.com/shahules786/mayavoz>.
  The unmodified reference source and original MIT copyright/license are
  retained under `scripts/reference/`. The exporter removes training-only
  initialization at runtime, strictly loads all network tensors, and converts
  temporal operations to equivalent spatial operations for Hailo.
- **Mayavoz Wave-U-Net Valentini 28-speaker checkpoint**, revision
  `96cec50659799abf06095a5f0a299415b8244591`:
  <https://huggingface.co/shahules786/mayavoz-waveunet-valentini-28spk>.
  The pinned model card declares **Apache-2.0**. The ONNX and quantized HEF are
  converted derivatives of these weights, not newly trained models.
  The Apache license is retained in `licenses/Apache-2.0.txt`.
- Conversion, packaging and inference additions are MIT-licensed; see `LICENSE`.
  This project is not affiliated with or endorsed by Mayavoz or Hailo.

## Dataset, calibration and listening examples

Valentini-Botinhao, Cassia. (2017). *Noisy speech database for training speech
enhancement algorithms and TTS models, 2016* [sound]. University of Edinburgh,
School of Informatics, Centre for Speech Technology Research (CSTR).
<https://doi.org/10.7488/ds/2117>.

The original dataset's end-user license is **Creative Commons Attribution 4.0
International**:
<https://creativecommons.org/licenses/by/4.0/>.
The source license text is retained in `licenses/CC-BY-4.0.txt`.
The original dataset references the CSTR VCTK speech corpus
<https://doi.org/10.7488/ds/1994>, DEMAND noise
<http://parole.loria.fr/DEMAND/>, and speech-shaped/babble noises
<http://homepages.inf.ed.ac.uk/cvbotinh/se/noises/>.

Pinned download mirror:
<https://huggingface.co/datasets/mrfakename/noisy-speech-files/tree/02bc68c5ad97ca55b9b7f3a7edd101585b0434e3>.
The provenance files identify original filenames, hashes and selection.
Calibration uses noisy 56-speaker training recordings, not test recordings.

The audio examples are **modified dataset recordings**, not new recordings:
mono 16 kHz PCM16 versions of the original clean/noisy test WAVs, plus outputs
enhanced by the released ONNX and HEF using the documented overlap-add
procedure. No peak normalization is applied. These audio files and enhancement
derivatives are distributed under **CC BY 4.0**, with this attribution.
They carry no endorsement by the original authors and no warranty.
Retain attribution, license links and the indication of modifications when
redistributing them.

## External software

Hailo DFC, HailoRT, firmware and Python bindings are separately obtained from
Hailo under their applicable terms; none are bundled. Users must have the
necessary licenses and supported hardware.

PyTorch, NumPy, SciPy, ONNX Runtime, ONNX, OmegaConf and pystoi retain their
upstream licenses; only dependency specifications are provided.
PESQ evaluation uses `pesq` 0.0.4. The Python wrapper and underlying ITU PESQ
reference implementation have their own terms; installing the wrapper is not
a grant of unrestricted commercial PESQ rights. Check the ITU/PESQ terms before
using or redistributing it. Metric implementations are not vendored here.
