import sys
import json
import joblib
import numpy as np

from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, precision_score,
    recall_score, f1_score, roc_curve
)

import config
from features import build_dataset


def compute_eer(y_true, y_scores):
    """Returns (EER in %, threshold at the EER point)."""
    if len(np.unique(y_true)) < 2:
        return 0.0, 0.5
    fpr, tpr, thresholds = roc_curve(y_true, y_scores, pos_label=1)
    fnr = 1 - tpr
    idx = np.nanargmin(np.abs(fnr - fpr))
    return (fpr[idx] + fnr[idx]) / 2 * 100, float(thresholds[idx])


def evaluate(name, model, X_dev, y_dev, X_eval, y_eval):
    dev_probs = model.predict_proba(X_dev)[:, 1]
    eval_probs = model.predict_proba(X_eval)[:, 1]

    dev_eer, thr = compute_eer(y_dev, dev_probs)      # threshold chosen on DEV
    eval_eer, _ = compute_eer(y_eval, eval_probs)     # headline number
    preds = (eval_probs >= thr).astype(int)

    res = {
        "model": name,
        "dev_eer_percent": float(dev_eer),
        "eval_eer_percent": float(eval_eer),
        "threshold_from_dev": thr,
        "eval_accuracy": float(accuracy_score(y_eval, preds)),
        "eval_balanced_accuracy": float(balanced_accuracy_score(y_eval, preds)),
        "eval_precision": float(precision_score(y_eval, preds, zero_division=0)),
        "eval_recall": float(recall_score(y_eval, preds, zero_division=0)),
        "eval_f1": float(f1_score(y_eval, preds, zero_division=0)),
        "genuine_flagged_as_spoof_percent": float(np.mean(preds[y_eval == 0] == 1) * 100),
        "spoof_accepted_as_genuine_percent": float(np.mean(preds[y_eval == 1] == 0) * 100),
    }
    print(f"\n--- {name} ---")
    print(f" Dev EER                   : {dev_eer:.2f}%")
    print(f" Eval EER (headline)       : {eval_eer:.2f}%")
    print(f" Threshold (from dev)      : {thr:.4f}")
    print(f" Eval balanced accuracy    : {res['eval_balanced_accuracy'] * 100:.2f}%")
    print(f" Genuine flagged as spoof  : {res['genuine_flagged_as_spoof_percent']:.2f}%")
    print(f" Spoof accepted as genuine : {res['spoof_accepted_as_genuine_percent']:.2f}%")
    return res, thr


def main():
    LIMIT = int(sys.argv[1]) if len(sys.argv) > 1 else None
    if LIMIT:
        print(f"*** QUICK-TEST MODE: using limit={LIMIT} per split ***")

    train_cache = None if LIMIT else "train_full_cache.npz"
    dev_cache = None if LIMIT else "dev_full_cache.npz"
    eval_cache = None if LIMIT else "eval_full_cache.npz"

    print("\nLoading features...")
    X_train, y_train_str = build_dataset(
        config.TRAIN_WAV_DIR, config.TRAIN_PROTOCOL, config.N_MFCC,
        limit=LIMIT, cache_path=train_cache)
    X_dev, y_dev_str = build_dataset(
        config.DEV_WAV_DIR, config.DEV_PROTOCOL, config.N_MFCC,
        limit=LIMIT, cache_path=dev_cache)
    X_eval, y_eval_str = build_dataset(
        config.EVAL_WAV_DIR, config.EVAL_PROTOCOL, config.N_MFCC,
        limit=LIMIT, cache_path=eval_cache)

    le = LabelEncoder()
    le.fit(["genuine", "spoof"])  # genuine=0, spoof=1
    y_train = le.transform(y_train_str)
    y_dev = le.transform(y_dev_str)
    y_eval = le.transform(y_eval_str)

    print(f"\nTrain : {len(y_train)} | Dev : {len(y_dev)} | Eval : {len(y_eval)}")
    print(f"Feature dimensions: {X_train.shape[1]}")

    # Scaler fitted on TRAIN ONLY, so dev/eval stay unseen.
    scaler = StandardScaler()
    X_train_s = scaler.fit_transform(X_train)
    X_dev_s = scaler.transform(X_dev)
    X_eval_s = scaler.transform(X_eval)

    candidates = {
        "ExtraTrees (baseline)": ExtraTreesClassifier(
            n_estimators=500, max_depth=40, max_features="sqrt",
            class_weight="balanced", random_state=42, n_jobs=-1),
        "Logistic Regression": LogisticRegression(
            C=0.05, max_iter=3000, class_weight="balanced"),
    }

    all_results, fitted = [], {}
    for name, mdl in candidates.items():
        print(f"\nTraining {name}...")
        mdl.fit(X_train_s, y_train)
        res, thr = evaluate(name, mdl, X_dev_s, y_dev, X_eval_s, y_eval)
        all_results.append(res)
        fitted[name] = (mdl, thr)

    # The model with the lowest DEV EER is deployed (selected without looking at eval).
    best = min(all_results, key=lambda r: r["dev_eer_percent"])["model"]
    model, thr = fitted[best]
    print(f"\nDeployed model (lowest dev EER): {best}")

    with open("results.json", "w") as f:
        json.dump({"deployed": best, "results": all_results}, f, indent=2)

    joblib.dump(model, getattr(config, "MODEL_PATH", "model.pkl"))
    joblib.dump(scaler, getattr(config, "SCALER_PATH", "scaler.pkl"))
    joblib.dump(le, "label_encoder.pkl")
    joblib.dump(float(thr), "threshold.pkl")
    print("Saved: model.pkl, scaler.pkl, label_encoder.pkl, threshold.pkl, results.json")


if __name__ == "__main__":
    main()