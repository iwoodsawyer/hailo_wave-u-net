# Measured Wave-U-Net results

Only the selected level-1, conv17+conv19+conv20 16-bit HEF and its FP32 ONNX
reference are distributed. Artifact hashes and settings are pinned in
[model provenance](provenance/model.json).

## Full test: 824 utterances

Valentini VoiceBank-DEMAND test speakers **p232 and p257**. All 824 paired
utterances were evaluated, not a selected subset.

| Signal | Mean standard STOI | Mean wideband PESQ | Summary | Per-utterance records |
| --- | ---: | ---: | --- | --- |
| Noisy input | 0.921089 | 1.966752 | Same inputs in both reports | Same inputs in both records |
| ONNX CPU | 0.933536 | 2.627330 | [JSON](reports/test-onnx.json) | [JSONL](reports/test-onnx.records.jsonl) |
| Selected Hailo-10H | 0.929932 | **2.462619** | [JSON](reports/test-hailo.json) | [JSONL](reports/test-hailo.records.jsonl) |

The selected HEF is 0.164710 PESQ below ONNX. Earlier 16-bit conv19+conv20
scored 2.437209; adding conv17 improved full-test PESQ by 0.025410.
That earlier model is not included in this repository or release.

## Validation and confirmation

| Panel | Files | ONNX STOI | ONNX PESQ | Hailo STOI | Hailo PESQ |
| --- | ---: | ---: | ---: | ---: | ---: |
| Original validation | 80 | 0.901122 | 2.330435 | 0.898168 | 2.240949 |
| New recording-disjoint confirmation | 80 | 0.872858 | 2.214804 | 0.868575 | 2.104552 |

[Original validation reports](reports/validation-hailo.json) and
[ONNX reference](reports/validation-onnx.json);
[confirmation reports](reports/confirmation-hailo.json) and
[ONNX reference](reports/confirmation-onnx.json) include exact means.
Matching `.records.jsonl` files contain every utterance.
Scores from different panels must not be treated as model improvements.

The original panel's eight speakers are excluded from the pretrained
28-speaker split, calibration and final test. The confirmation panel uses
different recordings from those same eight speakers: **recording-disjoint,
not speaker-disjoint from original validation**.

Further 16-bit conv15/conv16, optimization levels 2/4, and disabled bias
correction all reduced mean PESQ on both panels. They were not run on the full
test and are not release assets. The selected model was retained.

## Inference timing

Same-session benchmark on Windows 11, Intel64 Family 6 Model 186 Stepping 2;
Hailo-10H USB, HailoRT/firmware 5.5.0. ONNX Runtime 1.32.0 used
CPUExecutionProvider with two intra-op threads.

| Backend | Mean ms/window | Median ms/window | P95 ms/window | Timed inferences |
| --- | ---: | ---: | ---: | ---: |
| ONNX CPU | 34.45 | 34.30 | 35.65 | 240 |
| Hailo-10H | 40.14 | 39.99 | 41.28 | 240 |

Each window is 16,384 samples / **1.024 seconds**. Three sequentially rotated
rounds used one centered window from each of 80 confirmation WAVs, with ten
warmups per model per round. Wall time includes Python predict calls,
input/output copies and HailoRT float conversion. It excludes loading,
configuration, audio I/O, resampling, overlap-add and metrics.
Full-recording processing uses roughly two predictions per window duration
because of 50% overlap, plus boundary windows; these figures are not
end-to-end latency or a causal streaming delay.

The [raw timing report](reports/inference-timing.json) preserves the two
released models' measurements from a seven-model benchmark, not a fresh
two-model timing run. Model order and other system load can affect timing.

## Method and limitations

- Audio is downmixed/resampled to mono 16 kHz. Fixed-window predictions use
  50%-overlap **periodic Hamming summed without normalization**.
- Metrics are per-full-utterance arithmetic means: `pystoi` 0.4.1 standard
  STOI and `pesq` 0.0.4 wideband PESQ, with clean audio as reference.
  Metrics use floating-point predictions **before** PCM16 export.
- Calibration is fixed at 80 windows from 40 noisy training recordings /
  speakers, balanced across ten noise types and four source SNRs.
  Calibration/test/validation speakers are disjoint.
- The original validation panel was reused repeatedly, and test results had
  already been examined during optimization. Confirmation has now also been
  examined. These are engineering measurements, **not independent quality
  certification**, confidence intervals, or a new untouched test.
- Published Mayavoz results use different segmentation, duration, resampling
  and metric call order. These figures are not an exact reproduction.
- Listening examples are two predetermined recordings (the lexicographically
  first test file for each speaker), not the evaluation population.
  PCM16 export may round or clip samples; example reports record clipping.
- Rebuilding the compiler artifact does not carry over its measured quality
  automatically. Validate new hashes on hardware before publishing scores.

Historical metric JSON files preserve measurements; only machine-local
`model_file` paths were normalized for this portable package.
