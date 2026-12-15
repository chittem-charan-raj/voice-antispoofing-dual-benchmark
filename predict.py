import os
import sys
import joblib
from features import extract_universal_spoof_features

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_PATH = os.path.join(BASE_DIR, "model.pkl")
SCALER_PATH = os.path.join(BASE_DIR, "scaler.pkl")
LABEL_ENCODER_PATH = os.path.join(BASE_DIR, "label_encoder.pkl")
THRESHOLD_PATH = os.path.join(BASE_DIR, "threshold.pkl")

model = joblib.load(MODEL_PATH)
scaler = joblib.load(SCALER_PATH)
label_encoder = joblib.load(LABEL_ENCODER_PATH)

# Use the threshold calibrated on the dev set during training.
# Falls back to 0.50 only if threshold.pkl is missing.
if os.path.exists(THRESHOLD_PATH):
    THRESHOLD = float(joblib.load(THRESHOLD_PATH))
else:
    THRESHOLD = 0.50


def predict_audio(audio_path):
    """Returns (prediction, spoof_prob) or None if the file is missing."""
    if not os.path.exists(audio_path):
        print(f"\n[ERROR] File not found: '{audio_path}'")
        return None

    print(f"\nExtracting features for {os.path.basename(audio_path)}...")
    raw = extract_universal_spoof_features(audio_path).reshape(1, -1)
    scaled = scaler.transform(raw)

    spoof_prob = float(model.predict_proba(scaled)[0][1])
    genuine_prob = 1.0 - spoof_prob

    is_spoof = spoof_prob >= THRESHOLD
    prediction = "SPOOF" if is_spoof else "GENUINE"
    margin = abs(spoof_prob - THRESHOLD) * 100

    print("\n==========================================")
    print(" AUDIO SPOOFING DETECTION RESULT ")
    print("==========================================")
    print(f" File Name          : {os.path.basename(audio_path)}")
    print(f" Prediction         : {prediction}")
    print(f" Genuine Confidence : {genuine_prob * 100:.2f}%")
    print(f" Spoof Probability  : {spoof_prob * 100:.2f}%")
    print(f" Decision Threshold : {THRESHOLD * 100:.2f}%")
    print(f" Margin             : {'+' if is_spoof else '-'}{margin:.2f}% from threshold")
    print("==========================================\n")
    return prediction, spoof_prob


if __name__ == "__main__":
    target = sys.argv[1] if len(sys.argv) > 1 else os.path.join(BASE_DIR, "aa.wav")
    predict_audio(target)