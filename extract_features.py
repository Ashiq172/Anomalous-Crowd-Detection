# extract_features.py
import os
import cv2
import numpy as np
from pathlib import Path
from tqdm import tqdm

from r3d_PIPELINE1 import extract_video_features


# ---------------------------
# CONFIG
# ---------------------------

DATASET_ROOT = r"C:\Users\hp\Desktop\Anomaly project\data\Train"
OUT_DIR = Path("features")

CLIP_LEN = 16
STRIDE = 8

OUT_DIR.mkdir(exist_ok=True)


# ---------------------------
# Feature extraction
# ---------------------------

def process_split(label: str):
    src_dir = Path(DATASET_ROOT) / label
    assert src_dir.exists(), f"Missing folder: {src_dir}"

    dst_dir = OUT_DIR / label
    dst_dir.mkdir(exist_ok=True)

    videos = sorted([p for p in src_dir.iterdir() if p.suffix.lower() in (".mp4", ".avi", ".mov")])

    for video_path in tqdm(videos, desc=f"Extracting [{label}]"):
        out_path = dst_dir / f"{video_path.stem}.npy"

        # ---------------------------
        # Skip if already processed
        # ---------------------------
        if out_path.exists():
            continue

        cap = cv2.VideoCapture(str(video_path))
        frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        print(video_path.name, "frames:", frame_count)
        cap.release()

        feats = extract_video_features(
            video_path=str(video_path),
            clip_len=CLIP_LEN,
            stride=STRIDE
        )

        if feats is None or len(feats)==0:
            print("No features extracted")
            continue

        feats = feats.astype(np.float32)

        np.save(out_path, feats)


# ---------------------------
# Main
# ---------------------------

if __name__ == "__main__":
    for split in ["normal", "anomaly"]:
        process_split(split)
    print("Dataset feature extraction complete.")
