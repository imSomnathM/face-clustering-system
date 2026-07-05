#!/usr/bin/env python3
"""
Face Clustering CLI
===================

Groups an unorganized folder of photos by the identity of the person(s)
pictured, and assigns each detected face a 0-100 confidence score for its
cluster assignment.

Usage:
    python main.py --input dataset/ --output results/

See README.md for the full write-up of the approach.
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from src.detector import FaceDetector
from src.embedder import FaceEmbedder
from src.clustering import cluster_faces
from src.visualize import write_report, save_cluster_crops, build_montage

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def find_images(input_dir: Path):
    return sorted(p for p in input_dir.rglob("*") if p.suffix.lower() in IMG_EXTS)


def main():
    parser = argparse.ArgumentParser(description="Cluster photos of people by identity.")
    parser.add_argument("--input", required=True, help="Folder of unorganized images.")
    parser.add_argument("--output", default="results", help="Where to write clusters/report.")
    parser.add_argument("--eps", type=float, default=None,
                         help="Override DBSCAN eps (cosine distance). Auto-tuned if omitted.")
    parser.add_argument("--min-samples", type=int, default=2, help="DBSCAN min_samples.")
    parser.add_argument("--min-face-size", type=int, default=40, help="Minimum face size in pixels to detect.")
    parser.add_argument("--primary-only", action="store_true",
                         help="Only cluster the largest (primary subject) face per image, "
                              "ignoring bystanders in the background.")
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    input_dir = Path(args.input)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    image_paths = find_images(input_dir)
    if not image_paths:
        print(f"No images found in {input_dir}", file=sys.stderr)
        sys.exit(1)
    print(f"Found {len(image_paths)} images in {input_dir}")

    detector = FaceDetector(device=args.device, min_face_size=args.min_face_size)
    embedder = FaceEmbedder(device=args.device)

    embeddings = []
    face_crops = {}
    meta = []
    skipped = []

    for path in tqdm(image_paths, desc="Detecting & embedding faces"):
        try:
            img = Image.open(path).convert("RGB")
        except Exception as e:
            skipped.append((str(path), f"unreadable image: {e}"))
            continue

        faces = detector.detect(img)
        if not faces:
            skipped.append((str(path), "no face detected"))
            continue

        # if args.primary_only:
        #     primary = detector.largest_face(faces)
        #     faces = [primary] if primary else []

        primary = detector.largest_face(faces)

        if primary:
            faces = [primary]
        else:
            faces = []

        for face_idx, face in enumerate(faces):
            emb = embedder.embed(face.face_tensor)
            embeddings.append(emb)

            x1, y1, x2, y2 = [max(0, v) for v in face.box]
            crop = img.crop((x1, y1, x2, y2))
            face_uid = len(meta)
            face_crops[face_uid] = crop

            meta.append({
                "face_uid": face_uid,
                "source_file": str(path),
                "face_index": face_idx,
                "detection_confidence": round(face.det_prob * 100, 1),
                "box": [round(v, 1) for v in face.box],
            })

    if not embeddings:
        print("No faces could be embedded. Nothing to cluster.", file=sys.stderr)
        sys.exit(1)

    embeddings = np.stack(embeddings)

    print(f"Clustering {len(embeddings)} detected faces...")
    result = cluster_faces(embeddings, eps=args.eps, min_samples=args.min_samples)
    print(f"(eps used: {result.eps_used:.3f})")

    for i, m in enumerate(meta):
        m["cluster_id"] = int(result.labels[i])
        m["identity_confidence"] = round(float(result.confidences[i]), 1)

    save_cluster_crops(meta, face_crops, output_dir)
    report_path = write_report(meta, output_dir)

    montage_dir = output_dir / "montages"
    montage_dir.mkdir(exist_ok=True)
    clusters: dict = {}
    for m in meta:
        clusters.setdefault(m["cluster_id"], []).append(m)
    for cid, items in clusters.items():
        imgs = [face_crops[it["face_uid"]] for it in items]
        labels = [f"{it['identity_confidence']:.0f}%" for it in items]
        sheet = build_montage(imgs, labels)
        sheet.save(montage_dir / f"cluster_{cid:03d}.jpg", quality=90)

    print(f"\nDone. {len(embeddings)} faces -> {len(clusters)} identity clusters.")
    print(f"Report:              {report_path}")
    print(f"Cluster crops:       {output_dir / 'clusters'}")
    print(f"Contact sheets:      {montage_dir}")

    if skipped:
        print(f"\n{len(skipped)} image(s) skipped:")
        for path, reason in skipped:
            print(f"  - {path}: {reason}")


if __name__ == "__main__":
    main()
