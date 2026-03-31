#r3d_PIPELINE1.py
import os
import torch
import torchvision
import torchvision.transforms as T
import numpy as np
import cv2
from typing import List

import onnxruntime as ort


# ---------------------------
# Device / backend selection
# ---------------------------

def get_backend():
    """
    Returns:
        ("cuda", "torch") or ("cpu", "onnx")
    """
    if torch.cuda.is_available():
        return "cuda", "torch"
    return "cpu", "onnx"


# ---------------------------
# Model loading (PyTorch)
# ---------------------------

def load_r3d18(device: str) -> torch.nn.Module:
    weights = torchvision.models.video.R3D_18_Weights.DEFAULT
    model = torchvision.models.video.r3d_18(weights=weights)
    model.fc = torch.nn.Identity()
    model.eval().to(device)
    return model


# ---------------------------
# ONNX export / loading
# ---------------------------

def export_r3d18_to_onnx(onnx_path: str):
    if os.path.exists(onnx_path):
        return

    model = load_r3d18("cpu")
    model.eval()

    dummy = torch.randn(1, 3, 16, 112, 112)

    torch.onnx.export(
        model,
        dummy,
        onnx_path,
        input_names=["video"],
        output_names=["features"],
        opset_version=18,          # IMPORTANT
        dynamic_axes={             # batch only
            "video": {0: "batch"},
            "features": {0: "batch"}
        },
        do_constant_folding=True,
        dynamo=False
    )



def load_onnx_session(onnx_path: str) -> ort.InferenceSession:
    return ort.InferenceSession(
        onnx_path,
        providers=["CPUExecutionProvider"]
    )


# ---------------------------
# Video utilities
# ---------------------------

def read_video(video_path: str, resize: int = 112) -> List[np.ndarray]:
    cap = cv2.VideoCapture(video_path)
    frames = []

    if not cap.isOpened():
        raise IOError(f"Cannot open video: {video_path}")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        frame = cv2.resize(frame, (resize, resize))
        frames.append(frame)

    cap.release()
    return frames


def make_clips(frames, clip_len=16, stride=16):
    clips = []
    for i in range(0, len(frames) - clip_len + 1, stride):
        clips.append(np.stack(frames[i:i + clip_len]))
    return clips


# ---------------------------
# Preprocessing
# ---------------------------

_transform = T.Compose([
    T.ToTensor(),
    T.Normalize(
        mean=[0.43216, 0.394666, 0.37645],
        std=[0.22803, 0.22145, 0.216989]
    )
])

def preprocess_clip_np(clip):
    frames = [_transform(f).numpy() for f in clip]
    return np.stack(frames, axis=1)  # (C,T,H,W)


def preprocess_clip_torch(clip):
    frames = [_transform(f) for f in clip]
    return torch.stack(frames, dim=1)  # (C,T,H,W)


# ---------------------------
# Feature extraction
# ---------------------------

@torch.no_grad()
def extract_video_features(
    video_path: str,
    clip_len: int = 16,
    stride: int = 16,
    batch_size: int = 8
) -> np.ndarray:

    device, backend = get_backend()
    frames = read_video(video_path)
    clips = make_clips(frames, clip_len, stride)

    if len(clips) == 0:
        raise ValueError("Video too short")

    # ---------- GPU (PyTorch) ----------
    if backend == "torch":
        model = load_r3d18(device)
        feats_all = []

        for i in range(0, len(clips), batch_size):
            batch = torch.stack(
                [preprocess_clip_torch(c) for c in clips[i:i+batch_size]],
                dim=0
            ).to(device)

            feats = model(batch)
            feats_all.append(feats.cpu().numpy())

        return np.concatenate(feats_all, axis=0)

    # ---------- CPU (ONNX Runtime) ----------
    onnx_path = "r3d18.onnx"
    export_r3d18_to_onnx(onnx_path)
    session = load_onnx_session(onnx_path)

    feats_all = []
    for i in range(0, len(clips), batch_size):
        batch = np.stack(
            [preprocess_clip_np(c) for c in clips[i:i+batch_size]],
            axis=0
        ).astype(np.float32)

        feats = session.run(None, {"video": batch})[0]
        feats_all.append(feats)

    return np.concatenate(feats_all, axis=0)


# ---------------------------
# Mean pooling
# ---------------------------

def extract_mean_feature(video_path: str) -> np.ndarray:
    feats = extract_video_features(video_path)
    return feats.mean(axis=0)


# ---------------------------
# Standalone execution
# ---------------------------

if __name__ == "__main__":
    import sys

    if len(sys.argv) < 2:
        print("Usage: python r3d_PIPELINE1.py <video_path>")
        sys.exit(1)

    feat = extract_mean_feature(sys.argv[1])
    print("Feature shape:", feat.shape)
