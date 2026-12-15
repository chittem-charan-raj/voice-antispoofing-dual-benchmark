#!/usr/bin/env python3
"""
Retrains and Platt-calibrates the multi-layer wav2vec 2.0 classifier using cached
w2v_*.npz embeddings plus local_mic_spoof embeddings (~30 seconds on CPU).
"""
import json
import os
import pickle
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score, roc_curve
from sklearn.preprocessing import StandardScaler

from audio_preprocess import load_and_preprocess
from rawboost import augment_waveform
from wav2vec_features import embed_waveform, load_model

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
LOCAL_GEN_DIR = os.path.join(BASE_DIR, "local_mic_genuine")
LOCAL_SPOOF_DIR = os.path.join(BASE_DIR, "local_mic_spoof")
SR = 16000


def to_binary(y_str: np.ndarray) -> np.ndarray:
    return np.array([1 if str(v).lower() == "spoof" else 0 for v in y_str], dtype=np.int32)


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


def count_local_rows(folder: str, split_name: str) -> int:
    if not os.path.isdir(folder):
        return 0
    files = [f for f in os.listdir(folder) if f.lower().endswith((".wav", ".flac"))]
    if not files:
        return 0
    cut = max(1, int(0.7 * len(files)))
    if split_name == "train":
        return cut * 4  # 1 original + 3 augmented
    if split_name == "dev":
        return (len(files) - cut) * 2  # 1 original + 1 augmented
    return 0


def extract_local_spoof_w2v() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    if not os.path.isdir(LOCAL_SPOOF_DIR):
        return (
            np.empty((0, 13, 1536), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0, 13, 1536), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )
    files = sorted(
        os.path.join(LOCAL_SPOOF_DIR, f)
        for f in os.listdir(LOCAL_SPOOF_DIR)
        if f.lower().endswith((".wav", ".flac"))
    )
    if not files:
        return (
            np.empty((0, 13, 1536), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
            np.empty((0, 13, 1536), dtype=np.float32),
            np.empty((0,), dtype=np.int32),
        )

    print(f"Extracting wav2vec2 embeddings for {len(files)} local_mic_spoof clips...")
    extractor, model = load_model()
    cut = max(1, int(0.7 * len(files)))

    def run_split(file_list, n_aug, seed_base):
        embs = []
        for i, p in enumerate(file_list):
            wav, _ = load_and_preprocess(p, target_sr=SR, apply_vad=True)
            embs.append(embed_waveform(wav, extractor, model).astype(np.float32))
            for k in range(n_aug):
                wav_aug = augment_waveform(wav, sr=SR, seed=seed_base + i * 37 + k)
                embs.append(embed_waveform(wav_aug, extractor, model).astype(np.float32))
        X_s = np.asarray(embs, dtype=np.float32)
        y_s = np.ones(len(X_s), dtype=np.int32)
        return X_s, y_s

    X_tr, y_tr = run_split(files[:cut], n_aug=3, seed_base=700000)
    X_dv, y_dv = run_split(files[cut:], n_aug=1, seed_base=800000)
    return X_tr, y_tr, X_dv, y_dv


def make_domain_weights(n_base: int, n_local: int, local_share: float = 0.25) -> np.ndarray:
    if n_local <= 0 or n_base <= 0:
        return np.ones(n_base + max(0, n_local), dtype=np.float64)
    w_local = (local_share / (1.0 - local_share)) * (n_base / n_local)
    return np.concatenate([np.ones(n_base, dtype=np.float64), np.full(n_local, w_local, dtype=np.float64)])


def main():
    suffix = "_quick" if len(sys.argv) > 1 and sys.argv[1] == "quick" else ""
    tr = np.load(os.path.join(BASE_DIR, f"w2v_train{suffix}.npz"))
    dv = np.load(os.path.join(BASE_DIR, f"w2v_dev{suffix}.npz"))
    ev = np.load(os.path.join(BASE_DIR, f"w2v_eval{suffix}.npz"))

    X_train, y_train = tr["X"].astype(np.float32), to_binary(tr["y"])
    X_dev, y_dev = dv["X"].astype(np.float32), to_binary(dv["y"])
    X_eval, y_eval = ev["X"].astype(np.float32), to_binary(ev["y"])

    X_tr_sp, y_tr_sp, X_dv_sp, y_dv_sp = extract_local_spoof_w2v()
    if len(X_tr_sp) == 0:
        print("[WARNING] local_mic_spoof/ is empty! Run: python record_calibration_clips.py --mode spoof --clips 20")

    if len(X_tr_sp) > 0:
        X_train = np.concatenate([X_train, X_tr_sp], axis=0)
        y_train = np.concatenate([y_train, y_tr_sp], axis=0)
    if len(X_dv_sp) > 0:
        X_dev = np.concatenate([X_dev, X_dv_sp], axis=0)
        y_dev = np.concatenate([y_dev, y_dv_sp], axis=0)

    n_loc_tr = count_local_rows(LOCAL_GEN_DIR, "train") + len(X_tr_sp)
    n_loc_dv = count_local_rows(LOCAL_GEN_DIR, "dev") + len(X_dv_sp)
    w_train = make_domain_weights(max(1, len(X_train) - n_loc_tr), n_loc_tr, local_share=0.22)
    w_dev = make_domain_weights(max(1, len(X_dev) - n_loc_dv), n_loc_dv, local_share=0.25)

    n_layers = X_train.shape[1]
    print(f"Loaded embeddings -> Train: {X_train.shape} (local rows={n_loc_tr}), Dev: {X_dev.shape} (local rows={n_loc_dv}), Eval: {X_eval.shape}")

    layer_aucs = []
    for l in range(n_layers):
        sc = StandardScaler()
        x_tr_l = sc.fit_transform(X_train[:, l, :])
        x_dv_l = sc.transform(X_dev[:, l, :])
        probe = LogisticRegression(C=0.05, max_iter=500, class_weight="balanced", random_state=42)
        probe.fit(x_tr_l, y_train, sample_weight=w_train)
        auc = float(roc_auc_score(y_dev, probe.decision_function(x_dv_l), sample_weight=w_dev))
        layer_aucs.append(auc)
        print(f"  Layer {l:2d} Dev AUC: {auc:.4f}")

    early_top = sorted(range(0, min(5, n_layers)), key=lambda i: layer_aucs[i], reverse=True)[:2]
    upper_top = sorted(range(min(5, n_layers), n_layers), key=lambda i: layer_aucs[i], reverse=True)[:2]
    best_layers = sorted(early_top + upper_top)
    print(f"Selected complementary layers: {best_layers}")

    def concat_layers(X_arr: np.ndarray) -> np.ndarray:
        return np.concatenate([X_arr[:, l, :] for l in best_layers], axis=1)

    X_tr_f = concat_layers(X_train)
    X_dv_f = concat_layers(X_dev)
    X_ev_f = concat_layers(X_eval)

    scaler = StandardScaler()
    X_tr_sc = scaler.fit_transform(X_tr_f)
    X_dv_sc = scaler.transform(X_dv_f)
    X_ev_sc = scaler.transform(X_ev_f)

    clf = LogisticRegression(
        C=0.05,
        max_iter=1000,
        class_weight="balanced",
        random_state=42,
    )
    clf.fit(X_tr_sc, y_train, sample_weight=w_train)

    dev_raw = clf.decision_function(X_dv_sc).reshape(-1, 1)
    calibrator = LogisticRegression(C=1.0, class_weight="balanced")
    calibrator.fit(dev_raw, y_dev, sample_weight=w_dev)

    dev_cal_scores = calibrator.decision_function(dev_raw)
    dev_eer, cal_thr = compute_eer(y_dev, dev_cal_scores, sample_weight=w_dev)
    print(f"Weighted Dev EER: {dev_eer * 100:.2f}% | Calibrated Logit Threshold: {cal_thr:+.4f}")

    eval_raw = clf.decision_function(X_ev_sc).reshape(-1, 1)
    eval_cal_scores = calibrator.decision_function(eval_raw)

    eval_eer, _ = compute_eer(y_eval, eval_cal_scores)
    eval_auc = float(roc_auc_score(y_eval, eval_cal_scores))
    eval_acc = float(accuracy_score(y_eval, (eval_cal_scores >= cal_thr).astype(int)))
    eval_tdcf = compute_min_tdcf(y_eval, eval_cal_scores)

    bundle = {
        "clf": clf,
        "scaler": scaler,
        "calibrator": calibrator,
        "layers": best_layers,
        "layer_scores": layer_aucs,
        "threshold": cal_thr,
        "model_name": "facebook/wav2vec2-base",
    }
    with open(os.path.join(BASE_DIR, "wav2vec_model.pkl"), "wb") as f:
        pickle.dump(bundle, f)

    results = {
        "model": "Wav2Vec2_MultiLayer_Platt",
        "layers": best_layers,
        "dev_eer": round(dev_eer, 6),
        "threshold": round(cal_thr, 6),
        "test_eer": round(eval_eer, 6),
        "test_auc": round(eval_auc, 6),
        "test_accuracy": round(eval_acc, 6),
        "test_min_tdcf": round(eval_tdcf, 6),
    }
    with open(os.path.join(BASE_DIR, "results_wav2vec.json"), "w") as f:
        json.dump(results, f, indent=2)

    print(f"Done! Eval EER: {eval_eer * 100:.2f}% | AUC: {eval_auc:.4f} | Acc: {eval_acc * 100:.2f}%")


if __name__ == "__main__":
    main()