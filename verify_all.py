#!/usr/bin/env python3
"""
Automated pre-flight & post-training verification for the Dual-Model Anti-Spoofing pipeline.
Usage:
    python verify_all.py
"""
import ast
import json
import os
from pathlib import Path
import numpy as np

BASE = Path(__file__).resolve().parent
REQUIRED_SCRIPTS = [
    "config.py",
    "audio_preprocess.py",
    "rawboost.py",
    "record_calibration_clips.py",
    "features.py",
    "train_dsp.py",
    "wav2vec_features.py",
    "train_deep.py",
    "comparision.py",
]


def check_syntax():
    print("1. Checking Python script syntax...")
    for name in REQUIRED_SCRIPTS:
        p = BASE / name
        if not p.exists():
            raise FileNotFoundError(f"Missing required script: {name}")
        ast.parse(p.read_text(encoding="utf-8"), filename=name)
    print("   [OK] All 9 Python scripts exist and have valid syntax.")


def check_caches():
    print("2. Checking cached feature files...")
    expected = {
        "dsp_train_rb.npz": (2, 542),
        "dsp_dev_rb.npz": (2, 542),
        "dsp_eval.npz": (2, 542),
        "w2v_train.npz": (3, 1536),
        "w2v_dev.npz": (3, 1536),
        "w2v_eval.npz": (3, 1536),
    }
    for fname, (ndim, last_dim) in expected.items():
        p = BASE / fname
        if not p.exists():
            print(f"   [WARN] Cache missing: {fname}")
            continue
        d = np.load(p)
        shp = d["X"].shape
        assert len(shp) == ndim and shp[-1] == last_dim, f"{fname} has unexpected shape {shp}"
        print(f"   [OK] {fname}: shape={shp}")


def check_calibration_dirs():
    print("3. Checking local calibration audio folders...")
    for folder in ("local_mic_genuine", "local_mic_spoof"):
        d = BASE / folder
        if not d.exists():
            print(f"   [WARN] Missing folder: {folder}/")
            continue
        files = sorted(p for p in d.iterdir() if p.suffix.lower() in (".wav", ".flac"))
        print(f"   [OK] {folder}/: {len(files)} audio files")


def check_models_and_inference():
    print("4. Checking trained models, JSON metrics, and end-to-end inference...")
    from comparision import DSPPipeline, Wav2VecPipeline

    dsp = DSPPipeline(BASE)
    dsp.load()
    assert dsp.loaded, f"DSPPipeline failed to load: {dsp.error}"

    w2v = Wav2VecPipeline(BASE)
    w2v.load()
    assert w2v.loaded, f"Wav2VecPipeline failed to load: {w2v.error}"

    # Synthetic 2s speech-like signal smoke test
    t = np.linspace(0, 2.0, 32000, dtype=np.float32)
    dummy_y = (0.15 * np.sin(2 * np.pi * 180 * t) + 0.05 * np.sin(2 * np.pi * 540 * t)).astype(np.float32)

    r_dsp = dsp.predict(dummy_y, 16000, "smoke_test.wav")
    assert r_dsp.ok, f"DSP inference failed: {r_dsp.error}"

    r_w2v = w2v.predict(dummy_y, 16000, "smoke_test.wav")
    assert r_w2v.ok, f"Wav2Vec inference failed: {r_w2v.error}"

    for jf in ("results.json", "results_wav2vec.json"):
        jp = BASE / jf
        assert jp.exists(), f"Missing metrics file: {jf}"
        data = json.loads(jp.read_text(encoding="utf-8"))
        print(f"   [OK] {jf}: EER={data.get('test_eer')}, AUC={data.get('test_auc')}, Acc={data.get('test_accuracy')}")

    print(f"   [OK] Smoke test passed -> DSP={r_dsp.verdict} ({r_dsp.prob*100:.1f}%), W2V={r_w2v.verdict} ({r_w2v.score:+.3f})")


if __name__ == "__main__":
    check_syntax()
    check_caches()
    check_calibration_dirs()
    check_models_and_inference()
    print("\nALL CHECKS PASSED. Ready to launch: python comparision.py")