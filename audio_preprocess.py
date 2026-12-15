import math
import numpy as np
from scipy.signal import butter, resample_poly, sosfiltfilt

try:
    import soundfile as sf
except Exception:
    sf = None

TARGET_SR = 16000


def preprocess_waveform(
    y: np.ndarray,
    sr: int = TARGET_SR,
    apply_vad: bool = True,
    target_rms: float = 0.08,
) -> np.ndarray:
    """
    Unified acoustic conditioning used identically during training and GUI inference:
      1. Float32 conversion & DC-offset removal
      2. 80 Hz 4th-order Butterworth high-pass filter (removes fan/AC rumble)
      3. Energy-based Voice Activity Detection (strips dead silence)
      4. RMS loudness normalization with peak limiting
    """
    y = np.nan_to_num(np.asarray(y, dtype=np.float32).ravel())
    if len(y) == 0:
        return y

    # 1. Remove DC offset
    y = y - float(np.mean(y))

    # 2. 80 Hz High-Pass Filter
    if len(y) > 48:
        sos = butter(4, 80.0, btype="highpass", fs=sr, output="sos")
        y = sosfiltfilt(sos, y).astype(np.float32)

    # 3. Energy-based Voice Activity Detection (VAD)
    if apply_vad and len(y) > int(0.5 * sr):
        win = int(0.025 * sr)
        hop = int(0.010 * sr)
        n_frames = 1 + (len(y) - win) // hop
        if n_frames > 10:
            idx = np.arange(win)[None, :] + hop * np.arange(n_frames)[:, None]
            frames = y[idx]
            rms_frames = np.sqrt(np.mean(frames ** 2, axis=1)) + 1e-9
            noise_floor = float(np.percentile(rms_frames, 15))
            speech_peak = float(np.percentile(rms_frames, 95))

            if speech_peak / (noise_floor + 1e-9) > 2.0:
                thr = max(noise_floor * 2.2, speech_peak * 0.08)
                active = rms_frames > thr
                # 50 ms hangover padding around speech bursts
                pad = 5
                dilated = active.copy()
                for shift in range(1, pad + 1):
                    dilated[shift:] |= active[:-shift]
                    dilated[:-shift] |= active[shift:]

                sample_mask = np.zeros(len(y), dtype=bool)
                for f_idx, is_speech in enumerate(dilated):
                    if is_speech:
                        start = f_idx * hop
                        sample_mask[start : min(len(y), start + win)] = True

                y_voiced = y[sample_mask]
                if len(y_voiced) >= int(0.4 * sr):
                    y = y_voiced

    # 4. RMS Normalization + Peak Limiter
    rms = float(np.sqrt(np.mean(y ** 2))) + 1e-8
    if rms > 1e-5:
        y = y * (target_rms / rms)
        peak = float(np.max(np.abs(y)))
        if peak > 0.95:
            y = y * (0.95 / peak)

    return y.astype(np.float32)


def load_and_preprocess(
    path: str,
    target_sr: int = TARGET_SR,
    apply_vad: bool = True,
) -> tuple[np.ndarray, int]:
    """Load audio from disk, resample to 16 kHz mono, and apply unified conditioning."""
    if sf is not None:
        y, sr = sf.read(path, dtype="float32", always_2d=True)
        y = y.mean(axis=1)
    else:
        import librosa
        y, sr = librosa.load(path, sr=None, mono=True)

    y = np.nan_to_num(np.asarray(y, dtype=np.float32).ravel())
    if sr != target_sr:
        g = math.gcd(int(sr), target_sr)
        y = resample_poly(y, target_sr // g, int(sr) // g).astype(np.float32)

    if len(y) < target_sr // 4:
        raise ValueError(f"Audio shorter than 0.25 s: {path}")

    return preprocess_waveform(y, target_sr, apply_vad=apply_vad), target_sr