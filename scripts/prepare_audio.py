"""Read PCM16 WAVs at 16 kHz and write unnormalized PCM16 enhancements."""

import math
import wave
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly


def read_audio(path: Path) -> np.ndarray:
    with wave.open(str(path), "rb") as audio:
        if audio.getcomptype() != "NONE" or audio.getsampwidth() != 2:
            raise ValueError(f"Expected uncompressed PCM16 WAV: {path}")
        rate = audio.getframerate()
        channels = audio.getnchannels()
        values = np.frombuffer(audio.readframes(audio.getnframes()), dtype="<i2")
    waveform = values.reshape(-1, channels).astype(np.float32).mean(axis=1) / 32768
    if rate != 16000:
        divisor = math.gcd(rate, 16000)
        waveform = resample_poly(waveform, 16000 // divisor, rate // divisor)
    if waveform.size == 0 or not np.isfinite(waveform).all():
        raise ValueError(f"Input audio is empty or nonfinite: {path}")
    return waveform.astype(np.float32)


def write_audio(path: Path, waveform: np.ndarray) -> int:
    if waveform.ndim != 1 or not np.isfinite(waveform).all() or waveform.size == 0:
        raise ValueError("Output audio must be a nonempty finite one-dimensional array")
    pcm = np.rint(waveform * 32768)
    clipped = int(np.count_nonzero((pcm < -32768) | (pcm > 32767)))
    with path.open("xb") as target:
        with wave.open(target, "wb") as audio:
            audio.setnchannels(1)
            audio.setsampwidth(2)
            audio.setframerate(16000)
            audio.writeframes(np.clip(pcm, -32768, 32767).astype("<i2").tobytes())
    return clipped


