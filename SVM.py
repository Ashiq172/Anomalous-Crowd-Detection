# svm.py
import os
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

# CONFIG

FEATURE_DIR = "features"      # created by extract_features.py
MODEL_DIR = "models"
MODEL_PATH = os.path.join(MODEL_DIR, "svm_r3d.joblib")

os.makedirs(MODEL_DIR, exist_ok=True)

# Load features

def load_features(feature_dir):
    X = []
    y = []

    class_map = {
        "normal": 0,
        "anomaly": 1
    }

    for class_name, label in class_map.items():
        class_path = os.path.join(feature_dir, class_name)

        for file in os.listdir(class_path):
            if file.endswith(".npy"):
                feats = np.load(os.path.join(class_path, file))

                # 🔑 Mean pool over clips → (512,)
                feats = feats.mean(axis=0)

                X.append(feats)
                y.append(label)

    return np.array(X), np.array(y)

# Train SVM

def train():
    X, y = load_features(FEATURE_DIR)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=0.2,
        random_state=42,
        stratify=y
    )

    svm_pipeline = Pipeline([
        ("scaler", StandardScaler()),
        ("svm", SVC(
            class_weight="balanced",
            kernel="rbf",
            C=1.0,
            gamma="scale",
            probability=True
        ))
    ])

    svm_pipeline.fit(X_train, y_train)

    y_pred = svm_pipeline.predict(X_test)

    print("Accuracy:", accuracy_score(y_test, y_pred))
    print(classification_report(y_test, y_pred))

    joblib.dump(svm_pipeline, MODEL_PATH)
    print(f" Model saved to {MODEL_PATH}")

def load_model():
    return joblib.load(MODEL_PATH)

if __name__ == "__main__":
    train()
