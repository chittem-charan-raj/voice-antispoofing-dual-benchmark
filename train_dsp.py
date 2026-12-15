#!/usr/bin/env python3
"""
Retrains and Platt-calibrates the 542-d DSP model using cached RawBoost features
plus local_mic_genuine and local_mic_spoof clips with exact domain-balanced weights.
"""
import json
import os
import pickle
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import RobustScaler

import config
from audio_preprocess import load_and_preprocess
from features import build_dataset, extract_universal_spoof_features
from rawboost import augment_waveform

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_GEN_DIR = os.path.join(BASE_DIR, "local_mic_genuine")
LOCAL_SPOOF_DIR = os.path.join(BASE_DIR, "local_mic_spoof")


def compute_eer(y_true: np.ndarray, y_score: np.ndarray, sample_weight=None) -> tuple[float, float]:
    fpr, tpr, thresholds = roc_curve(y_true, y_score, pos_label=1, sample_weight=sample_weight)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fnr - fpr)))
    return float((fpr[idx] + fnr[idx]) / 2.0), float(thresholds[idx])


def compute_min_tdcf(y_true: np.ndarray, y_score: np.ndarray) -> float:
    fpr, tpr, _ = roc_curve(y_true, y_score, pos_label=1)
    fnr = 1.0 - tpr
    p_tar, p_spoof = 0.9405, 0.05
    c1 = p_tar * 1.0
    c2 = p_spoof * 10.0 * 0.99
    tdcf = c1 * fnr + c2 * fpr
    return float(np.min(tdcf) / (min(c1, c2) + 1e-12))


def calibrate_prefit(base_clf, X_dev: np.ndarray, y_dev: np.ndarray, sample_weight=None):
    try:
        from sklearn.frozen import FrozenEstimator
        cal = CalibratedClassifierCV(FrozenEstimator(base_clf), method="sigmoid")
    except ImportError:
        cal = CalibratedClassifierCV(base_clf, cv="prefit", method="sigmoid")
    try:
        cal.fit(X_dev, y_dev, sample_weight=sample_weight)
    except TypeError:
        cal.fit(X_dev, y_dev)
    return cal


def to_binary(y_str: np.ndarray) -> np.ndarray:
    return np.array([1 if str(v).lower() == "spoof" else 0 for v in y_str], dtype=np.int32)


def extract_local_folder_split(
    folder: str, label_int: int, split_name: str, seed_offset: int
) -> tuple[np.ndarray, np.ndarray]:
    if not os.path.isdir(folder):
        return np.empty((0, 542), dtype=np.float32), np.empty((0,), dtype=np.int32)
    files = sorted(
        os.path.join(folder, f)
        for f in os.listdir(folder)
        if f.lower().endswith((".wav", ".flac"))
    )
    if not files:
        return np.empty((0, 542), dtype=np.float32), np.empty((0,), dtype=np.int32)

    cut = max(1, int(0.7 * len(files)))
    chosen = files[:cut] if split_name == "train" else files[cut:]
    n_aug = 3 if split_name == "train" else 1

    feats = []
    for i, p in enumerate(chosen):
        y, sr = load_and_preprocess(p, target_sr=16000, apply_vad=True)
        feats.append(extract_universal_spoof_features(y, sr))
        for k in range(n_aug):
            y_aug = augment_waveform(y, sr=sr, seed=seed_offset + i * 41 + k)
            feats.append(extract_universal_spoof_features(y_aug, sr))

    X_loc = np.asarray(feats, dtype=np.float32)
    y_loc = np.full(len(X_loc), label_int, dtype=np.int32)
    return X_loc, y_loc


def make_domain_weights(n_base: int, n_local: int, local_share: float = 0.25) -> np.ndarray:
    if n_local <= 0 or n_base <= 0:
        return np.ones(n_base + max(0, n_local), dtype=np.float64)
    w_local = (local_share / (1.0 - local_share)) * (n_base / n_local)
    return np.concatenate([np.ones(n_base, dtype=np.float64), np.full(n_local, w_local, dtype=np.float64)])


def main():
    print("1/4 Loading cached DSP features + extracting local calibration splits...")
    X_train, y_train_s = build_dataset(
        config.TRAIN_WAV_DIR,
        config.TRAIN_PROTOCOL,
        cache_path=os.path.join(BASE_DIR, "dsp_train_rb.npz"),
        augment=True,
        local_mic_dir=LOCAL_GEN_DIR,
        split_name="train",
    )
    X_dev, y_dev_s = build_dataset(
        config.DEV_WAV_DIR,
        config.DEV_PROTOCOL,
        cache_path=os.path.join(BASE_DIR, "dsp_dev_rb.npz"),
        augment=False,
        local_mic_dir=LOCAL_GEN_DIR,
        split_name="dev",
    )
    X_eval, y_eval_s = build_dataset(
        config.EVAL_WAV_DIR,
        config.EVAL_PROTOCOL,
        cache_path=os.path.join(BASE_DIR, "dsp_eval.npz"),
        augment=False,
        local_mic_dir=None,
        split_name="eval",
    )

    y_train = to_binary(y_train_s)
    y_dev = to_binary(y_dev_s)
    y_eval = to_binary(y_eval_s)

    X_tr_gen, y_tr_gen = extract_local_folder_split(LOCAL_GEN_DIR, 0, "train", 300000)
    X_dv_gen, y_dv_gen = extract_local_folder_split(LOCAL_GEN_DIR, 0, "dev", 400000)
    X_tr_sp, y_tr_sp = extract_local_folder_split(LOCAL_SPOOF_DIR, 1, "train", 500000)
    X_dv_sp, y_dv_sp = extract_local_folder_split(LOCAL_SPOOF_DIR, 1, "dev", 600000)

    if len(X_tr_sp) == 0:
        print("[WARNING] local_mic_spoof/ is empty! Run: python record_calibration_clips.py --mode spoof --clips 20")

    for X_add, y_add in ((X_tr_gen, y_tr_gen), (X_tr_sp, y_tr_sp)):
        if len(X_add) > 0:
            X_train = np.vstack([X_train, X_add])
            y_train = np.concatenate([y_train, y_add])

    for X_add, y_add in ((X_dv_gen, y_dv_gen), (X_dv_sp, y_dv_sp)):
        if len(X_add) > 0:
            X_dev = np.vstack([X_dev, X_add])
            y_dev = np.concatenate([y_dev, y_add])

    n_loc_tr = len(X_tr_gen) + len(X_tr_sp)
    n_loc_dv = len(X_dv_gen) + len(X_dv_sp)
    w_train = make_domain_weights(len(X_train) - n_loc_tr, n_loc_tr, local_share=0.22)
    w_dev = make_domain_weights(len(X_dev) - n_loc_dv, n_loc_dv, local_share=0.25)

    print(f"    Train: {X_train.shape} (local rows={n_loc_tr}), Dev: {X_dev.shape} (local rows={n_loc_dv}), Eval: {X_eval.shape}")

    print("2/4 Fitting RobustScaler and domain-weighted HistGradientBoostingClassifier...")
    scaler = RobustScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_dev_sc = scaler.transform(X_dev)
    X_eval_sc = scaler.transform(X_eval)

    base_clf = HistGradientBoostingClassifier(
        max_iter=350,
        learning_rate=0.05,
        max_depth=6,
        min_samples_leaf=20,
        l2_regularization=1.5,
        class_weight="balanced",
        random_state=42,
    )
    base_clf.fit(X_train_sc, y_train, sample_weight=w_train)

    print("3/4 Platt-calibrating probabilities on Dev split...")
    cal_clf = calibrate_prefit(base_clf, X_dev_sc, y_dev, sample_weight=w_dev)

    dev_probs = cal_clf.predict_proba(X_dev_sc)[:, 1]
    dev_eer, cal_thr = compute_eer(y_dev, dev_probs, sample_weight=w_dev)
    print(f"    Weighted Dev EER: {dev_eer * 100:.2f}% | Calibrated Threshold: {cal_thr:.4f}")

    print("4/4 Evaluating on Eval split & saving artifacts...")
    eval_probs = cal_clf.predict_proba(X_eval_sc)[:, 1]
    eval_eer, _ = compute_eer(y_eval, eval_probs)
    eval_auc = float(roc_auc_score(y_eval, eval_probs))
    eval_acc = float(accuracy_score(y_eval, (eval_probs >= cal_thr).astype(int)))
    eval_tdcf = compute_min_tdcf(y_eval, eval_probs)

    with open(os.path.join(BASE_DIR, "model.pkl"), "wb") as f:
        pickle.dump(cal_clf, f)
    with open(os.path.join(BASE_DIR, "scaler.pkl"), "wb") as f:
        pickle.dump(scaler, f)
    with open(os.path.join(BASE_DIR, "threshold.pkl"), "wb") as f:
        pickle.dump({"threshold": cal_thr}, f)

    results = {
        "model": "DSP_542d_HistGB_Platt",
        "dev_eer": round(dev_eer, 6),
        "threshold": round(cal_thr, 6),
        "test_eer": round(eval_eer, 6),
        "test_auc": round(eval_auc, 6),
        "test_accuracy": round(eval_acc, 6),
        "test_min_tdcf": round(eval_tdcf, 6),
    }
    with open(os.path.join(BASE_DIR, "results.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"Done! Eval EER: {eval_eer * 100:.2f}% | AUC: {eval_auc:.4f} | Acc: {eval_acc * 100:.2f}%")


if __name__ == "__main__":
    main()