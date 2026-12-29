"""Paired, deterministic distortions for mono 16 kHz utterances."""

import numpy as np
from scipy.signal import resample_poly


CONDITIONS = (
    "clean", "band8", "mulaw", "alaw",
    "band8_snr20", "band8_snr10", "snr20", "snr10",
)


def _g711(samples: np.ndarray, law: str) -> np.ndarray:
    """Encode and decode G.711 at 8 kHz, with saturation only at PCM16 input."""
    try:
        import audioop
    except ImportError as exc:
        raise RuntimeError("G.711 needs audioop. For Python >=3.13 install audioop-lts.") from exc

    pcm = np.clip(np.rint(samples * 32768), -32768, 32767).astype(np.int16)
    if law == "mulaw":
        decoded = audioop.ulaw2lin(audioop.lin2ulaw(pcm.tobytes(), 2), 2)
    elif law == "alaw":
        decoded = audioop.alaw2lin(audioop.lin2alaw(pcm.tobytes(), 2), 2)
    else:
        raise ValueError(f"Unknown G.711 law {law!r}")
    return np.frombuffer(decoded, dtype=np.int16).astype(np.float64) / 32768


def transform(samples: np.ndarray, condition: str, *, seed: int = 0) -> np.ndarray:
    """Process one normalized waveform without modifying its length or source.

    The bandwidth control uses an anti-aliased 8 kHz round trip. The codec
    conditions insert G.711 between the same resamplers. White Gaussian noise
    is added at 16 kHz, after any resampling. Its SNR uses the whole signal
    including pauses. Use the same seed per source across all conditions.

    No peak normalization or output clipping. Store float WAV to preserve
    peaks outside [-1, 1], especially after adding noise.
    """
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown condition {condition!r}")
    x = np.asarray(samples)
    if x.ndim != 1 or not x.size or x.dtype.kind != "f":
        raise ValueError("Expected a nonempty mono floating-point waveform")
    if not np.isfinite(x).all() or np.max(np.abs(x)) > 1:
        raise ValueError("Expected finite input samples in [-1, 1]")
    if condition == "clean":
        return x.copy()

    y = x.astype(np.float64, copy=False)
    if condition.startswith("band8") or condition in ("mulaw", "alaw"):
        y = resample_poly(y, 1, 2)
        if condition in ("mulaw", "alaw"):
            y = _g711(y, condition)
        # Decimating an odd length rounds up to the next sample.
        y = resample_poly(y, 2, 1)[:x.size]

    if "snr" in condition:
        db = int(condition.split("snr")[1])
        power = np.mean(y * y)
        if power == 0:
            raise ValueError("Cannot set a finite SNR for silent audio")
        noise = np.random.default_rng(seed).standard_normal(y.size)
        y = y + noise * np.sqrt(power / np.mean(noise * noise)) * 10 ** (-db / 20)
    return y.astype(np.float32)
