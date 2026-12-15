"""
Retrain the spoof detector on ASVspoof 2017 (cached features) + YOUR OWN recordings.

Folder layout (next to this file):
    genuine_own/   -> your real voice, recorded directly into your mic   (.wav / .flac)
    spoof_own/     -> replayed audio: play a recording through a speaker/phone and
                      record that playback with the SAME mic             (.wav / .flac)

Run:   python train_custom.py          (add --fast for a quicker, rougher run)

Long recordings are cut into 3-second chunks, so a few 1-2 minute files are enough
to start. Your samples are given extra weight so the model adapts to your setup.
Old model files are backed up as *_asv_backup.pkl before being replaced.
"""
import os
import sys
import glob
import shutil
import tempfile
import warnings

import numpy as np
import joblib
import librosa
import soundfile as sf
from sklearn.ensemble import ExtraTreesClassifier
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from features import extract_universal_spoof_features

warnings.filterwarnings("ignore")
BASE = os.path.dirname(os.path.abspath(__file__))
SR = 16000
CHUNK_SEC = 3
FAST = "--fast" in sys.argv   # fewer folds/trees: much quicker, slightly rougher estimate
OWN_WEIGHT = 15          # how much more each own sample counts vs an ASVspoof sample


def load_cache(name):
    d = np.load(os.path.join(BASE, name))
    return d["X"], (d["y"] == "spoof").astype(int)


def own_features(folders, label):
    X, y, groups = [], [], []
    files = []
    for folder in folders:
        for ext in ("*.wav", "*.flac"):
            files += glob.glob(os.path.join(BASE, folder, ext))
    files = sorted(set(files))
    tmp = tempfile.mkdtemp()
    for gi, path in enumerate(files):
        audio, _ = librosa.load(path, sr=SR, mono=True)
        step = CHUNK_SEC * SR
        n = 0
        for s in range(0, len(audio), step):
            seg = audio[s:s + step]
            if len(seg) < SR * 1.5:
                continue
            p = os.path.join(tmp, "c.wav")
            sf.write(p, seg, SR)
            X.append(extract_universal_spoof_features(p))
            y.append(label)
            groups.append(os.path.relpath(path, BASE))
            n += 1
        print(f"  {os.path.basename(path)}: {n} chunks")
    shutil.rmtree(tmp, ignore_errors=True)
    return np.array(X), np.array(y), groups, len(files)


def make_model(n):
    return ExtraTreesClassifier(n_estimators=n, max_depth=40, max_features="sqrt",
                                random_state=42, n_jobs=-1)


def main():
    print("Loading ASVspoof cached features...")
    Xa, ya = load_cache("train_full_cache.npz")
    Xd, yd = load_cache("dev_full_cache.npz")
    Xa, ya = np.vstack([Xa, Xd]), np.concatenate([ya, yd])

    print("\nExtracting your genuine recordings...")
    Xg, yg, gg, ng = own_features(("genuine_own", "genuine"), 0)
    print("Extracting your spoof (replay) recordings...")
    Xs, ys, gs, ns = own_features(("spoof_own", "spoof"), 1)

    if ng < 3 or ns < 3:
        print(f"\n[!] Need at least 3 files in each folder (found genuine={ng}, spoof={ns}).")
        print("    Aim for 5-10 files each, recorded in different rooms/times/distances.")
        return

    Xo = np.vstack([Xg, Xs])
    yo = np.concatenate([yg, ys])
    groups = np.array(gg + gs)
    print(f"\nOwn samples: {len(yo)} chunks ({int((yo == 0).sum())} genuine, {int((yo == 1).sum())} spoof)")

    # ---- cross-validation: always test on files the model has NOT seen
    k = min(3 if FAST else 5, len(set(groups)))
    oof = np.zeros(len(yo))
    for fold, (tr, te) in enumerate(GroupKFold(n_splits=k).split(Xo, yo, groups), 1):
        X = np.vstack([Xa, Xo[tr]])
        y = np.concatenate([ya, yo[tr]])
        w = np.concatenate([np.ones(len(ya)), np.full(len(tr), OWN_WEIGHT)])
        sc = StandardScaler().fit(X)
        m = make_model(150 if FAST else 300).fit(sc.transform(X), y, sample_weight=w)
        oof[te] = m.predict_proba(sc.transform(Xo[te]))[:, 1]
        print(f"  fold {fold}/{k} done")

    best_t, best_ba = 0.5, 0
    for t in np.arange(0.05, 0.96, 0.01):
        p = (oof >= t).astype(int)
        ba = 0.5 * ((p[yo == 0] == 0).mean() + (p[yo == 1] == 1).mean())
        if ba > best_ba:
            best_t, best_ba = float(t), ba
    p50 = (oof >= 0.5).astype(int)
    print("\n=== Held-out results on YOUR recordings (files unseen during training) ===")
    print(f" Accuracy @0.50          : {(p50 == yo).mean() * 100:.1f}%")
    print(f" Best threshold          : {best_t:.2f}  (balanced accuracy {best_ba * 100:.1f}%)")
    print(f" Mean spoof prob genuine : {oof[yo == 0].mean():.3f}")
    print(f" Mean spoof prob spoof   : {oof[yo == 1].mean():.3f}")

    # ---- final model on everything
    print("\nTraining final model...")
    X = np.vstack([Xa, Xo])
    y = np.concatenate([ya, yo])
    w = np.concatenate([np.ones(len(ya)), np.full(len(yo), OWN_WEIGHT)])
    scaler = StandardScaler().fit(X)
    model = make_model(300 if FAST else 500).fit(scaler.transform(X), y, sample_weight=w)

    for f in ("model.pkl", "scaler.pkl", "threshold.pkl"):
        src = os.path.join(BASE, f)
        if os.path.exists(src):
            shutil.copy(src, os.path.join(BASE, f.replace(".pkl", "_asv_backup.pkl")))
    joblib.dump(model, os.path.join(BASE, "model.pkl"))
    joblib.dump(scaler, os.path.join(BASE, "scaler.pkl"))
    joblib.dump(best_t, os.path.join(BASE, "threshold.pkl"))
    print(f"Saved model.pkl, scaler.pkl, threshold.pkl (threshold={best_t:.2f}). Restart the GUI.")


if __name__ == "__main__":
    main()