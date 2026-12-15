"""
Score audio files with the wav2vec2 model (needs wav2vec_model.pkl from train_deep.py).

Usage:
    python predict_deep.py aa.wav bb.wav
    python predict_deep.py                 # defaults to aa.wav and bb.wav
"""
import os
import sys
import joblib

from wav2vec_features import load_model, embed_file

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
BUNDLE_PATH = os.path.join(BASE_DIR, "wav2vec_model.pkl")


def main():
    if not os.path.exists(BUNDLE_PATH):
        print("wav2vec_model.pkl not found. Run wav2vec_features.py and train_deep.py first.")
        return

    bundle = joblib.load(BUNDLE_PATH)
    layers, scaler, clf, thr = bundle["layers"], bundle["scaler"], bundle["clf"], bundle["threshold"]

    print("Loading wav2vec2...")
    extractor, model = load_model()

    files = sys.argv[1:] or [os.path.join(BASE_DIR, "aa.wav"), os.path.join(BASE_DIR, "bb.wav")]
    print(f"\nDecision threshold (from dev, on the score scale): {thr:+.3f}\n")
    for path in files:
        if not os.path.exists(path):
            print(f"[not found] {path}")
            continue
        emb = embed_file(path, extractor, model).astype("float32")      # (13, 1536)
        x = emb[layers, :].reshape(1, -1)
        score = float(clf.decision_function(scaler.transform(x))[0])   # higher = more spoof-like
        verdict = "SPOOF" if score >= thr else "GENUINE"
        print(f"{os.path.basename(path):20s} {verdict:8s} score {score:+8.2f}  (threshold {thr:+.2f}, margin {score - thr:+.2f})")


if __name__ == "__main__":
    main()