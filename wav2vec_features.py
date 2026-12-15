#!/usr/bin/env python3
"""
Extract wav2vec 2.0 hidden-state embeddings (13 layers x 1536 dims) on CPU.
Includes unified high-pass + VAD preprocessing, RawBoost augmentation on train,
and automatic ingestion of `local_mic_genuine/` calibration recordings.

Usage:
    python wav2vec_features.py         # full dataset
    python wav2vec_features.py 600     # quick test (600 files per split)
"""
import os
import sys
import time
import warnings
import numpy as np
import torch
from transformers import Wav2Vec2FeatureExtractor, Wav2Vec2Model

import config
from audio_preprocess import load_and_preprocess, preprocess_waveform
from rawboost import augment_waveform

warnings.filterwarnings("ignore")

MODEL_NAME = "facebook/wav2vec2-base"
SR = 16000
MAX_SECONDS = 6
MIN_SECONDS = 1
CHUNK = 500
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_MIC_DIR = os.path.join(BASE_DIR, "local_mic_genuine")
GENUINE_WORDS = ("genuine", "bonafide", "real")


def load_model():
    torch.set_num_threads(os.cpu_count() or 4)
    try:
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME)
        model = Wav2Vec2Model.from_pretrained(MODEL_NAME).eval()
    except Exception:
        extractor = Wav2Vec2FeatureExtractor.from_pretrained(MODEL_NAME, local_files_only=True)
        model = Wav2Vec2Model.from_pretrained(MODEL_NAME, local_files_only=True).eval()
    return extractor, model


@torch.inference_mode()
def embed_waveform(y: np.ndarray, extractor, model) -> np.ndarray:
    """y: conditioned 16 kHz mono waveform -> (13, 1536) float16 [mean | std]."""
    y = preprocess_waveform(y, sr=SR, apply_vad=True)
    if len(y) < SR * MIN_SECONDS:
        y = np.pad(y, (0, SR * MIN_SECONDS - len(y)), mode="wrap")
    y = y[: SR * MAX_SECONDS]

    inputs = extractor(y, sampling_rate=SR, return_tensors="pt")
    out = model(inputs.input_values, output_hidden_states=True)
    hs = torch.stack(out.hidden_states)[:, 0]  # (13, T, 768)
    mean = hs.mean(dim=1)
    std = hs.std(dim=1)
    emb = torch.cat([mean, std], dim=1)  # (13, 1536)
    return np.nan_to_num(emb.numpy()).astype(np.float16)


def list_items(name: str, wav_dir: str, protocol_file: str, limit: int | None = None):
    if not os.path.exists(protocol_file) or not os.path.exists(wav_dir):
        print(f"[WARNING] Path error. Check wav_dir '{wav_dir}' or protocol '{protocol_file}'")
        return []

    with open(protocol_file, "r") as f:
        lines = [ln.strip().split() for ln in f if len(ln.strip().split()) >= 2]

    if limit is not None:
        half = limit // 2
        gen = [l for l in lines if l[1].lower() in GENUINE_WORDS][:half]
        spo = [l for l in lines if l[1].lower() not in GENUINE_WORDS][:half]
        lines = gen + spo

    items = []
    for parts in lines:
        filename = parts[0]
        label = "genuine" if parts[1].lower() in GENUINE_WORDS else "spoof"
        base = os.path.splitext(filename)[0]
        candidates = [
            os.path.join(wav_dir, filename),
            os.path.join(wav_dir, f"{base}.wav"),
            os.path.join(wav_dir, f"{base}.flac"),
        ]
        path = next((p for p in candidates if os.path.exists(p)), None)
        if path:
            items.append((path, label, name == "train", 1))

    # Append local microphone calibration clips (70% train, 30% dev)
    if os.path.isdir(LOCAL_MIC_DIR) and name in ("train", "dev"):
        mic_files = sorted(
            os.path.join(LOCAL_MIC_DIR, f)
            for f in os.listdir(LOCAL_MIC_DIR)
            if f.lower().endswith((".wav", ".flac"))
        )
        if mic_files:
            cut = max(1, int(0.7 * len(mic_files)))
            chosen = mic_files[:cut] if name == "train" else mic_files[cut:]
            n_aug = 3 if name == "train" else 1
            for p in chosen:
                items.append((p, "genuine", True, n_aug))

    return items


def build_split(name: str, wav_dir: str, protocol_file: str, extractor, model, limit: int | None = None):
    final_path = os.path.join(BASE_DIR, f"w2v_{name}{'_quick' if limit else ''}.npz")
    if os.path.exists(final_path):
        print(f"[{name}] already done -> {os.path.basename(final_path)}")
        return

    items = list_items(name, wav_dir, protocol_file, limit)
    if not items:
        print(f"[{name}] no files found, skipping.")
        return

    part_dir = os.path.join(BASE_DIR, f"w2v_parts{'_quick' if limit else ''}", name)
    os.makedirs(part_dir, exist_ok=True)

    n_chunks = (len(items) + CHUNK - 1) // CHUNK
    start_time = time.time()
    print(f"\n[{name}] {len(items)} source items across {n_chunks} chunks")

    for c in range(n_chunks):
        part_path = os.path.join(part_dir, f"part_{c:04d}.npz")
        chunk_items = items[c * CHUNK : (c + 1) * CHUNK]
        if os.path.exists(part_path):
            continue

        X, y = [], []
        for i, (path, label, do_aug, n_aug) in enumerate(chunk_items, 1):
            try:
                wav, _ = load_and_preprocess(path, target_sr=SR, apply_vad=True)
                X.append(embed_waveform(wav, extractor, model))
                y.append(label)
                if do_aug:
                    for k in range(n_aug):
                        wav_aug = augment_waveform(wav, sr=SR, seed=c * 10000 + i * 37 + k)
                        X.append(embed_waveform(wav_aug, extractor, model))
                        y.append(label)
            except Exception as e:
                print(f"  skipped {os.path.basename(path)}: {e}")

            if i % 50 == 0:
                print(f"  [{name}] chunk {c + 1}/{n_chunks}  item {i}/{len(chunk_items)}", flush=True)

        np.savez_compressed(part_path, X=np.array(X, dtype=np.float16), y=np.array(y))
        elapsed = (time.time() - start_time) / 60.0
        print(f"  [{name}] saved chunk {c + 1}/{n_chunks} ({len(X)} embeddings, {elapsed:.1f} min)", flush=True)

    Xs, ys = [], []
    for c in range(n_chunks):
        d = np.load(os.path.join(part_dir, f"part_{c:04d}.npz"))
        if len(d["X"]) > 0:
            Xs.append(d["X"])
            ys.append(d["y"])
    X_all = np.concatenate(Xs)
    y_all = np.concatenate(ys)
    np.savez_compressed(final_path, X=X_all, y=y_all)
    print(f"[{name}] finished: {X_all.shape} -> {os.path.basename(final_path)}")


def main():
    limit = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if limit:
        print(f"*** QUICK-TEST MODE: {limit} files per split ***")

    print("Loading wav2vec2-base...")
    extractor, model = load_model()

    splits = [
        ("train", config.TRAIN_WAV_DIR, config.TRAIN_PROTOCOL),
        ("dev", config.DEV_WAV_DIR, config.DEV_PROTOCOL),
        ("eval", config.EVAL_WAV_DIR, config.EVAL_PROTOCOL),
    ]
    for name, wav_dir, protocol in splits:
        build_split(name, wav_dir, protocol, extractor, model, limit)

    print("\nAll done. Next: python train_deep.py" + (" quick" if limit else ""))


if __name__ == "__main__":
    main()