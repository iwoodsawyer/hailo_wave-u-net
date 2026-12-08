# Before and after speech enhancement

Two predetermined full test utterances: the lexicographically first file from
each final-test speaker. These are listening examples, not aggregate metrics.
All WAVs are mono 16 kHz PCM16, aligned in length, without peak normalization.

| Original utterance | Before: noisy | After: ONNX | After: selected Hailo | Clean reference |
| --- | --- | --- | --- | --- |
| p232_001 | [Listen](p232_001/noisy.wav) | [Listen](p232_001/onnx.wav) | [Listen](p232_001/hailo.wav) | [Listen](p232_001/clean.wav) |
| p257_001 | [Listen](p257_001/noisy.wav) | [Listen](p257_001/onnx.wav) | [Listen](p257_001/hailo.wav) | [Listen](p257_001/clean.wav) |

Download a WAV to play it if GitHub does not provide an inline player.
Each enhanced WAV has a same-stem JSON report identifying the exact model and
input/output hashes, reconstruction convention and PCM16 clipping count.
[examples.json](examples.json) records original source hashes, conversion,
model hashes and floating-point quality metrics before PCM16 export.

| Example | Noisy PESQ | ONNX PESQ | Hailo PESQ |
| --- | ---: | ---: | ---: |
| p232_001 | 2.925 | 3.552 | 3.102 |
| p257_001 | 2.762 | 2.962 | 2.499 |

These are floating-point evaluation scores, not scores recomputed from the
rounded enhanced WAVs. Enhancement does not improve every utterance: the
selected Hailo model reduces PESQ on p257_001. Both examples also have lower
STOI after enhancement; exact values are retained in the provenance.
See [the full 824-utterance evaluation](../RESULTS.md) for aggregate quality.

## Attribution and modifications

Valentini-Botinhao, Cassia. (2017). *Noisy speech database for training speech
enhancement algorithms and TTS models, 2016* [sound]. University of Edinburgh,
School of Informatics, CSTR. <https://doi.org/10.7488/ds/2117>.

Original source WAVs are from the pinned
[VoiceBank-DEMAND mirror](https://huggingface.co/datasets/mrfakename/noisy-speech-files/tree/02bc68c5ad97ca55b9b7f3a7edd101585b0434e3)
test archives. Modifications: downmix/resample to mono 16 kHz and PCM16 export;
`onnx.wav` and `hailo.wav` additionally apply the released speech-enhancement
model and 50%-overlap periodic-Hamming reconstruction without normalization.
The clean references are resampled originals, not model outputs.

Audio and enhancement derivatives: **CC BY 4.0**,
<https://creativecommons.org/licenses/by/4.0/>.
Retain this credit and indication of modifications on redistribution.
See [NOTICE.md](../NOTICE.md) and [the retained license](../licenses/CC-BY-4.0.txt).
No endorsement or warranties are implied.
