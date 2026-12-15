import os
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
import librosa
import numpy as np

from audio_preprocess import load_and_preprocess, preprocess_waveform
from rawboost import augment_waveform

warnings.filterwarnings("ignore", category=UserWarning)

FEATURE_GROUPS = {
    "LFCC (Mean/Std/D1/D2)": (0, 240),
    "MFCC (Mean/Std/D1/D2)": (240, 480),
    "Spectral Contrast": (480, 494),
    "Chroma STFT": (494, 518),
    "Tonnetz": (518, 530),
    "Centroid/Rolloff/Bandwidth": (530, 536),
    "Flatness/ZCR/RMS": (536, 542),
}


def extract_lfcc(y: np.ndarray, sr: int = 16000, n_lfcc: int = 40, n_fft: int = 512, hop_length: int = 160) -> np.ndarray:
    stft = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length))
    n_filters = 40
    n_stft_bins = stft.shape[0]

    filter_bank = np.linspace(0, n_stft_bins, n_filters + 2, dtype=int)
    fbanks = np.zeros((n_filters, n_stft_bins))
    for i in range(n_filters):
        fbanks[i, filter_bank[i] : filter_bank[i + 2]] = 1.0

    speech_power = np.dot(fbanks, stft)
    speech_power = np.where(speech_power == 0, np.finfo(float).eps, speech_power)
    log_power = 10.0 * np.log10(speech_power)
    return librosa.feature.mfcc(S=log_power, n_mfcc=n_lfcc)


def extract_universal_spoof_features(audio_input, target_sr: int = 16000) -> np.ndarray:
    """
    Universal 542-d DSP Feature Extractor.
    Accepts either a file path (str/Path) or a pre-conditioned waveform (np.ndarray).
    """
    if isinstance(audio_input, (str, Path)):
        y, sr = load_and_preprocess(str(audio_input), target_sr=target_sr, apply_vad=True)
    else:
        y = preprocess_waveform(np.asarray(audio_input, dtype=np.float32), sr=target_sr, apply_vad=True)
        sr = target_sr

    # Pre-emphasis filter
    if len(y) > 1:
        y = np.append(y[0], y[1:] - 0.97 * y[:-1]).astype(np.float32)

    # Minimum 1.0 second duration guard
    min_samples = target_sr
    if len(y) < min_samples:
        y = np.pad(y, (0, min_samples - len(y)), mode="wrap")

    # 1. LFCC + Deltas (240 dims)
    lfcc = extract_lfcc(y, sr=sr, n_lfcc=40)
    lfcc_d1 = librosa.feature.delta(lfcc)
    lfcc_d2 = librosa.feature.delta(lfcc, order=2)

    # 2. MFCC + Deltas (240 dims)
    mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40)
    mfcc_d1 = librosa.feature.delta(mfcc)
    mfcc_d2 = librosa.feature.delta(mfcc, order=2)

    # 3. Spectral Contrast, Chroma, Tonnetz (50 dims)
    spec_contrast = librosa.feature.spectral_contrast(y=y, sr=sr)
    chroma = librosa.feature.chroma_stft(y=y, sr=sr)
    y_harmonic = librosa.effects.harmonic(y)
    if np.max(np.abs(y_harmonic)) == 0:
        y_harmonic = y
    tonnetz = librosa.feature.tonnetz(y=y_harmonic, sr=sr)

    # 4. Spectral Dynamics & Energy Summaries (12 dims)
    spec_centroid = librosa.feature.spectral_centroid(y=y, sr=sr)
    spec_rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    spec_bandwidth = librosa.feature.spectral_bandwidth(y=y, sr=sr)
    spec_flatness = librosa.feature.spectral_flatness(y=y)
    zcr = librosa.feature.zero_crossing_rate(y=y)
    rms = librosa.feature.rms(y=y)

    feature_vector = np.hstack([
        np.mean(lfcc, axis=1), np.std(lfcc, axis=1),
        np.mean(lfcc_d1, axis=1), np.std(lfcc_d1, axis=1),
        np.mean(lfcc_d2, axis=1), np.std(lfcc_d2, axis=1),
        np.mean(mfcc, axis=1), np.std(mfcc, axis=1),
        np.mean(mfcc_d1, axis=1), np.std(mfcc_d1, axis=1),
        np.mean(mfcc_d2, axis=1), np.std(mfcc_d2, axis=1),
        np.mean(spec_contrast, axis=1), np.std(spec_contrast, axis=1),
        np.mean(chroma, axis=1), np.std(chroma, axis=1),
        np.mean(tonnetz, axis=1), np.std(tonnetz, axis=1),
        np.mean(spec_centroid, axis=1), np.std(spec_centroid, axis=1),
        np.mean(spec_rolloff, axis=1), np.std(spec_rolloff, axis=1),
        np.mean(spec_bandwidth, axis=1), np.std(spec_bandwidth, axis=1),
        np.mean(spec_flatness, axis=1), np.std(spec_flatness, axis=1),
        np.mean(zcr, axis=1), np.std(zcr, axis=1),
        np.mean(rms, axis=1), np.std(rms, axis=1),
    ])

    return np.nan_to_num(feature_vector, nan=0.0, posinf=0.0, neginf=0.0)


def _process_task(task):
    audio_path, label, n_aug, seed = task
    try:
        y, sr = load_and_preprocess(audio_path, target_sr=16000, apply_vad=True)
        out = [(extract_universal_spoof_features(y, sr), label)]
        for k in range(n_aug):
            y_aug = augment_waveform(y, sr=sr, seed=seed + k * 9973)
            out.append((extract_universal_spoof_features(y_aug, sr), label))
        return out
    except Exception:
        return []


def collect_local_mic_tasks(local_mic_dir: str | None, split_name: str, augment: bool) -> list[tuple]:
    if not local_mic_dir or not os.path.isdir(local_mic_dir):
        return []
    files = sorted(
        os.path.join(local_mic_dir, f)
        for f in os.listdir(local_mic_dir)
        if f.lower().endswith((".wav", ".flac"))
    )
    if not files:
        return []
    cut = max(1, int(0.7 * len(files)))
    if split_name == "train":
        chosen = files[:cut]
        n_aug = 3 if augment else 0
    elif split_name == "dev":
        chosen = files[cut:]
        n_aug = 1
    else:
        return []
    return [(p, "genuine", n_aug, 100000 + i * 31) for i, p in enumerate(chosen)]


def build_dataset(
    wav_dir: str,
    protocol_file: str,
    n_mfcc: int = 40,
    limit: int | None = None,
    cache_path: str | None = None,
    augment: bool = False,
    local_mic_dir: str | None = None,
    split_name: str = "train",
):
    if cache_path and os.path.exists(cache_path):
        print(f"Loading cached DSP features from '{cache_path}'...")
        data = np.load(cache_path)
        return data["X"], data["y"]

    if not os.path.exists(protocol_file) or not os.path.exists(wav_dir):
        print(f"[WARNING] Path error. Check wav_dir ('{wav_dir}') or protocol ('{protocol_file}')")
        return np.array([]), np.array([])

    with open(protocol_file, "r") as f:
        lines = [line.strip().split() for line in f if len(line.strip().split()) >= 2]

    if limit is not None:
        half = limit // 2
        gen = [l for l in lines if l[1].lower() in ("genuine", "bonafide", "real")][:half]
        spo = [l for l in lines if l[1].lower() not in ("genuine", "bonafide", "real")][:half]
        selected_lines = gen + spo
    else:
        selected_lines = lines

    tasks = []
    for idx, parts in enumerate(selected_lines):
        filename = parts[0]
        label = "genuine" if parts[1].lower() in ("genuine", "bonafide", "real") else "spoof"
        base_name = os.path.splitext(filename)[0]
        candidates = [
            os.path.join(wav_dir, filename),
            os.path.join(wav_dir, f"{base_name}.wav"),
            os.path.join(wav_dir, f"{base_name}.flac"),
        ]
        audio_path = next((p for p in candidates if os.path.exists(p)), None)
        if audio_path:
            n_aug = 1 if augment else 0
            tasks.append((audio_path, label, n_aug, idx * 17 + 7))

    tasks.extend(collect_local_mic_tasks(local_mic_dir, split_name, augment))

    X, y = [], []
    max_workers = min(8, os.cpu_count() or 4)
    with ProcessPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(_process_task, t) for t in tasks]
        for future in as_completed(futures):
            for feat, label in future.result():
                X.append(feat)
                y.append(label)

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)

    if cache_path and len(X) > 0:
        np.savez_compressed(cache_path, X=X, y=y)

    return X, y