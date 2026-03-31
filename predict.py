# predict.py
import os
import sys
import joblib
import numpy as np

from r3d_PIPELINE1 import extract_mean_feature

# ---------------------------
# CONFIG
# ---------------------------

MODEL_PATH = "models/svm_r3d.joblib"

CLASS_MAP = {
    0: "NORMAL",
    1: "ANOMALY / VIOLENCE"
}


# ---------------------------
# Main
# ---------------------------

def predict(video_path):
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("Trained SVM model not found. Train first.")

    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video not found: {video_path}")

    model = joblib.load(MODEL_PATH)

    # Extract feature
    feature = extract_mean_feature(video_path)
    feature = feature.reshape(1, -1)

    # Prediction
    pred = model.predict(feature)[0]
    prob = model.predict_proba(feature)[0][pred]

    if prob<0.7:
        pred = 0

    print("Prediction:", CLASS_MAP[pred])
    print(f"Confidence: {prob:.2f}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <video_path>")
        sys.exit(1)

    predict(sys.argv[1])
