#!/usr/bin/env python3
"""Compute ArcFace cosine similarity between two face images."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
from insightface.app import FaceAnalysis


def load_largest_face(app: FaceAnalysis, image_path: Path) -> np.ndarray:
    img = cv2.imread(str(image_path))
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    faces = app.get(img)
    if not faces:
        raise RuntimeError(f"No face detected in {image_path}")

    face = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
    emb = getattr(face, "normed_embedding", None)
    if emb is None:
        emb = face.embedding
        emb = emb / (np.linalg.norm(emb) + 1e-12)
    return emb.astype(np.float32)


def arcface_similarity(emb_a: np.ndarray, emb_b: np.ndarray) -> float:
    return float(np.dot(emb_a, emb_b))


def main() -> None:
    parser = argparse.ArgumentParser(description="ArcFace cosine similarity between two images")
    parser.add_argument("image_a", type=Path, help="first image path")
    parser.add_argument("image_b", type=Path, help="second image path")
    parser.add_argument(
        "--model",
        default="buffalo_l",
        help="insightface model pack (default: buffalo_l, includes ArcFace)",
    )
    parser.add_argument("--ctx-id", type=int, default=0, help="GPU id, use -1 for CPU")
    parser.add_argument("--det-thresh", type=float, default=0.2, help="face detection score threshold")
    parser.add_argument("--det-size", type=int, default=640, help="detector input size (square)")
    args = parser.parse_args()

    providers = ["CPUExecutionProvider"] if args.ctx_id < 0 else ["CUDAExecutionProvider", "CPUExecutionProvider"]
    app = FaceAnalysis(name=args.model, providers=providers)
    det_size = (args.det_size, args.det_size)
    app.prepare(ctx_id=max(args.ctx_id, 0), det_size=det_size, det_thresh=args.det_thresh)

    emb_a = load_largest_face(app, args.image_a)
    emb_b = load_largest_face(app, args.image_b)
    sim = arcface_similarity(emb_a, emb_b)

    print(f"Image A: {args.image_a}")
    print(f"Image B: {args.image_b}")
    print(f"ArcFace cosine similarity: {sim:.4f}")


if __name__ == "__main__":
    main()
