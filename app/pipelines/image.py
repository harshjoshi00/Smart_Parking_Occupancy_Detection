"""
Image detection pipeline — detect objects on single images or entire folders.
"""

import cv2
import os
import glob
from ..detector import YOLODetector
from ..visualizer import Visualizer
from .. import config


def run(input_path, output_path=None, model_path=None):
    """
    Detect objects on a single image or all images in a folder.

    Args:
        input_path:  Path to an image file or folder of images.
        output_path: Output directory for annotated images (auto-created).
        model_path:  YOLO model weights path.
    """
    print("=" * 60)
    print("  YOLO IMAGE DETECTION")
    print("=" * 60)

    detector = YOLODetector(model_path=model_path)
    viz = Visualizer()

    # Collect images
    image_exts = (".jpg", ".jpeg", ".png", ".bmp", ".tiff", ".webp")
    if os.path.isdir(input_path):
        images = []
        for ext in image_exts:
            images.extend(glob.glob(os.path.join(input_path, f"*{ext}")))
            images.extend(glob.glob(os.path.join(input_path, f"*{ext.upper()}")))
        images = sorted(set(images))
    elif os.path.isfile(input_path):
        images = [input_path]
    else:
        print(f"[ERROR] Path not found: {input_path}")
        return

    if not images:
        print(f"[ERROR] No images found at: {input_path}")
        return

    # Output dir
    if output_path is None:
        output_path = os.path.join(config.OUTPUT_DIR, "images")
    os.makedirs(output_path, exist_ok=True)

    print(f"\n  Images found: {len(images)}")
    print(f"  Output dir:   {output_path}\n")

    total_detections = 0
    for i, img_path in enumerate(images, 1):
        frame = cv2.imread(img_path)
        if frame is None:
            print(f"  [{i}/{len(images)}] SKIP (unreadable): {img_path}")
            continue

        # Detect
        detections = detector.detect(frame)
        total_detections += len(detections)

        # Annotate
        annotated = frame.copy()
        viz.draw_detections(annotated, detections)
        viz.draw_hud(annotated, detections)

        # Save
        out_name = os.path.basename(img_path)
        out_file = os.path.join(output_path, f"det_{out_name}")
        cv2.imwrite(out_file, annotated)

        print(f"  [{i}/{len(images)}] {len(detections)} objects → {out_file}")

    print(f"\n{'=' * 60}")
    print(f"  DONE — {total_detections} total detections across {len(images)} images")
    print(f"{'=' * 60}\n")
