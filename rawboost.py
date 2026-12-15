import numpy as np
from scipy.signal import butter, fftconvolve, lfilter, sosfiltfilt
from audio_preprocess import preprocess_waveform


def _rand_fir(n_taps: int, rng: np.random.Generator) -> np.ndarray:
    h = rng.uniform(-1.0, 1.0, size=n_taps)
    h /= np.sum(np.abs(h)) + 1e-8
    return h


def lnl_convolutive_noise(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """RawBoost Algorithm 1: Linear and non-linear convolutive distortion."""
    n_f = int(rng.integers(2, 5))
    y = np.zeros_like(x, dtype=np.float64)
    x64 = x.astype(np.float64)
    for j in range(1, n_f + 1):
        taps = int(rng.integers(5, 25))
        b = _rand_fir(taps, rng)
        comp = lfilter(b, [1.0], x64 ** j)
        y += comp / (j ** 1.5)
    y = y / (np.max(np.abs(y)) + 1e-8) * (np.max(np.abs(x64)) + 1e-8)
    return y.astype(np.float32)


def isd_additive_noise(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """RawBoost Algorithm 2: Impulsive signal-dependent additive noise."""
    p = float(rng.uniform(0.005, 0.03))
    g_sd = float(rng.uniform(0.5, 2.0))
    mask = (rng.random(len(x)) < p).astype(np.float32)
    impulses = rng.uniform(-1.0, 1.0, size=len(x)).astype(np.float32) * mask
    noise = g_sd * x * impulses
    return (x + noise).astype(np.float32)


def ssi_additive_noise(x: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """RawBoost Algorithm 3: Stationary signal-independent colored noise."""
    white = rng.standard_normal(len(x)).astype(np.float64)
    b = _rand_fir(int(rng.integers(10, 40)), rng)
    colored = lfilter(b, [1.0], white).astype(np.float32)
    colored /= np.sqrt(np.mean(colored ** 2)) + 1e-8

    snr_db = float(rng.uniform(12.0, 32.0))
    sig_rms = float(np.sqrt(np.mean(x ** 2))) + 1e-8
    noise_rms = sig_rms / (10.0 ** (snr_db / 20.0))
    return (x + colored * noise_rms).astype(np.float32)


def mic_room_sim(x: np.ndarray, sr: int, rng: np.random.Generator) -> np.ndarray:
    """Simulates laptop/phone mic frequency response and mild indoor room tail."""
    y = x.astype(np.float32)
    if len(y) > 64:
        low = float(rng.uniform(100.0, 220.0))
        high = float(rng.uniform(6200.0, 7600.0))
        sos = butter(3, [low, high], btype="bandpass", fs=sr, output="sos")
        y = sosfiltfilt(sos, y).astype(np.float32)

    # Synthetic exponential room impulse response (40 - 120 ms)
    rt_samples = int(sr * float(rng.uniform(0.04, 0.12)))
    if rt_samples > 16:
        t = np.linspace(0.0, 1.0, rt_samples, dtype=np.float32)
        rir = rng.standard_normal(rt_samples).astype(np.float32) * np.exp(-6.0 * t)
        rir[0] = 1.0
        rir /= np.sqrt(np.sum(rir ** 2)) + 1e-8
        y = fftconvolve(y, rir, mode="full")[: len(y)].astype(np.float32)

    return y


def augment_waveform(
    y: np.ndarray,
    sr: int = 16000,
    seed: int | None = None,
) -> np.ndarray:
    """Applies randomized RawBoost + room/mic simulation and re-conditions output."""
    rng = np.random.default_rng(seed)
    out = y.copy()

    if rng.random() < 0.85:
        out = lnl_convolutive_noise(out, rng)
    if rng.random() < 0.50:
        out = isd_additive_noise(out, rng)
    if rng.random() < 0.85:
        out = ssi_additive_noise(out, rng)
    if rng.random() < 0.75:
        out = mic_room_sim(out, sr, rng)

    return preprocess_waveform(out, sr=sr, apply_vad=False)