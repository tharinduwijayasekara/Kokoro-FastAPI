import numpy as np
from scipy.signal import fftconvolve

PEAK_CEILING = 0.99
# A decay that falls 60 dB over T seconds: 10**(-60/20) = exp(-ln(1000) * t / T)
LN_1000 = 6.907755278982137


def apply_gain_db(audio: np.ndarray, gain_db: float) -> np.ndarray:
    return audio * 10 ** (gain_db / 20)


EARLY_TAP_MS = (7, 11, 17, 23, 31, 42, 53, 67, 79)


def reverb_impulse_response(
    sample_rate: int, decay_s: float, early: float = 0.0, seed: int = 0
) -> np.ndarray:
    if decay_s <= 0:
        raise ValueError("reverb decay must be positive")
    t = np.arange(int(decay_s * sample_rate)) / sample_rate
    rng = np.random.default_rng(seed)
    tail = rng.standard_normal(t.size) * np.exp(-LN_1000 * t / decay_s)
    tail /= np.linalg.norm(tail)
    if early <= 0:
        return tail
    # Early taps share `early` of the total energy, the tail the rest
    taps = np.zeros_like(tail)
    for ms in EARLY_TAP_MS:
        idx = int(ms * sample_rate / 1000)
        if idx < taps.size:
            taps[idx] = rng.choice([-1.0, 1.0]) * rng.uniform(0.5, 1.0)
    if not np.any(taps):
        return tail
    taps /= np.linalg.norm(taps)
    return np.sqrt(1 - early) * tail + np.sqrt(early) * taps


def apply_reverb(
    audio: np.ndarray,
    mix: float,
    decay_s: float,
    early: float = 0.0,
    sample_rate: int = 24000,
) -> np.ndarray:
    if mix <= 0:
        return audio
    wet = fftconvolve(audio, reverb_impulse_response(sample_rate, decay_s, early))
    dry = np.pad(audio, (0, wet.size - audio.size))
    return (1 - mix) * dry + mix * wet


def limit_peak(audio: np.ndarray, ceiling: float = PEAK_CEILING) -> np.ndarray:
    peak = float(np.max(np.abs(audio))) if audio.size else 0.0
    return audio * (ceiling / peak) if peak > ceiling else audio


def apply_post_effects(
    audio: np.ndarray,
    gain_db: float,
    reverb_mix: float,
    reverb_decay_s: float,
    reverb_early: float = 0.0,
    sample_rate: int = 24000,
) -> np.ndarray:
    audio = apply_gain_db(audio, gain_db)
    audio = apply_reverb(audio, reverb_mix, reverb_decay_s, reverb_early, sample_rate)
    return limit_peak(audio)
