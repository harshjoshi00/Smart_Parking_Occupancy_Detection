"""
Create best-accuracy detection results from the PKLot test dataset.
Outputs:
  - result_images/  — annotated images with bounding boxes
  - best_results.mp4 — smooth video compilation of all detected images
  - best_samples/    — top 10 best detection images (highest object count)
"""

import cv2
import os
import glob
import sys
import time
import numpy as np

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ultralytics import YOLO


def draw_premium_detections(frame, boxes, model, frame_idx=0, total_frames=0):
    """Draw premium-quality bounding boxes with class-specific colors and HUD."""
    h, w = frame.shape[:2]
    
    # Color scheme: green for empty, red for occupied
    colors = {
        "space-empty": (0, 200, 80),      # Green
        "space-occupied": (0, 60, 220),    # Red
    }
    
    class_counts = {}
    
    for box in boxes:
        cls_id = int(box.cls[0])
        conf = float(box.conf[0])
        name = model.names[cls_id]
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        
        color = colors.get(name, (200, 200, 200))
        class_counts[name] = class_counts.get(name, 0) + 1
        
        # Draw filled semi-transparent box
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.addWeighted(overlay, 0.25, frame, 0.75, 0, frame)
        
        # Draw border
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        # Label with confidence
        label = f"{name} {conf:.0%}"
        font = cv2.FONT_HERSHEY_SIMPLEX
        scale = 0.40
        thick = 1
        (tw, th), _ = cv2.getTextSize(label, font, scale, thick)
        
        # Label background
        cv2.rectangle(frame, (x1, y1 - th - 6), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, label, (x1 + 2, y1 - 3), font, scale, (255, 255, 255), thick)
    
    # ── Premium HUD ──
    scale_f = max(1.0, w / 1280)
    pad = int(12 * scale_f)
    font = cv2.FONT_HERSHEY_SIMPLEX
    line_h = int(22 * scale_f)
    
    empty_count = class_counts.get("space-empty", 0)
    occupied_count = class_counts.get("space-occupied", 0)
    total = empty_count + occupied_count
    
    # HUD panel
    hud_lines = 6
    hud_w = int(280 * scale_f)
    hud_h = pad * 2 + line_h * hud_lines + int(30 * scale_f)
    
    overlay = frame.copy()
    cv2.rectangle(overlay, (pad, pad), (pad + hud_w, pad + hud_h), (15, 15, 15), -1)
    cv2.addWeighted(overlay, 0.80, frame, 0.20, 0, frame)
    cv2.rectangle(frame, (pad, pad), (pad + hud_w, pad + hud_h), (60, 60, 60), 1)
    
    x = pad + int(10 * scale_f)
    y = pad + int(22 * scale_f)
    
    # Title
    cv2.putText(frame, "YOLO26m PARKING DETECTOR", (x, y), font,
                0.50 * scale_f, (0, 220, 255), max(1, int(1.5 * scale_f)))
    y += int(line_h * 1.3)
    
    # Separator
    cv2.line(frame, (x, y - int(5 * scale_f)),
             (pad + hud_w - int(10 * scale_f), y - int(5 * scale_f)),
             (70, 70, 70), 1)
    
    # Total
    cv2.putText(frame, f"Total Spaces: {total}", (x, y), font,
                0.45 * scale_f, (255, 255, 255), 1)
    y += line_h
    
    # Empty (green)
    cv2.putText(frame, f"  Empty: {empty_count}", (x, y), font,
                0.42 * scale_f, (0, 200, 80), 1)
    y += line_h
    
    # Occupied (red)
    cv2.putText(frame, f"  Occupied: {occupied_count}", (x, y), font,
                0.42 * scale_f, (0, 60, 220), 1)
    y += int(line_h * 1.2)
    
    # Occupancy bar
    if total > 0:
        occ_ratio = occupied_count / total
        bar_w = hud_w - int(20 * scale_f)
        bar_h = int(12 * scale_f)
        cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (40, 40, 40), -1)
        # Green part (empty)
        cv2.rectangle(frame, (x, y), (x + int(bar_w * (1 - occ_ratio)), y + bar_h),
                      (0, 200, 80), -1)
        # Red part (occupied)
        if occ_ratio > 0:
            cv2.rectangle(frame, (x + int(bar_w * (1 - occ_ratio)), y),
                          (x + bar_w, y + bar_h), (0, 60, 220), -1)
        y += bar_h + int(8 * scale_f)
        cv2.putText(frame, f"Occupancy: {occ_ratio:.0%}", (x, y), font,
                    0.38 * scale_f, (180, 180, 180), 1)
        y += line_h
    
    # Frame counter
    if total_frames > 0:
        progress = frame_idx / max(total_frames, 1)
        bar_w = hud_w - int(20 * scale_f)
        bar_h = int(8 * scale_f)
        cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (40, 40, 40), -1)
        cv2.rectangle(frame, (x, y), (x + int(bar_w * progress), y + bar_h),
                      (0, 180, 255), -1)
        y += bar_h + int(6 * scale_f)
        cv2.putText(frame, f"Frame {frame_idx}/{total_frames}", (x, y), font,
                    0.35 * scale_f, (140, 140, 140), 1)
    
    # Model info bottom-right
    info = "YOLO26m | PKLot | mAP50-95: 99.5%"
    (tw, _), _ = cv2.getTextSize(info, font, 0.35 * scale_f, 1)
    cv2.putText(frame, info, (w - tw - 10, h - 10), font,
                0.35 * scale_f, (120, 120, 120), 1)
    
    return frame, total


def main():
    print("=" * 60)
    print("  BEST ACCURACY RESULTS — YOLO26m on PKLot Dataset")
    print("=" * 60)
    
    model_path = "runs/detect/parking_detector26/weights/best.pt"
    test_dir = "test/images"
    result_img_dir = "result_images"
    best_dir = "best_samples"
    output_video = "best_results.mp4"
    
    # Use optimal settings for PKLot images (same perspective as training)
    conf = 0.25
    imgsz = 1280
    
    # Load model
    print(f"\n  Model: {model_path}")
    model = YOLO(model_path)
    print(f"  Classes: {list(model.names.values())}")
    print(f"  Settings: conf={conf}, imgsz={imgsz}")
    
    # Collect test images
    images = sorted(glob.glob(os.path.join(test_dir, "*.jpg")))
    if not images:
        images = sorted(glob.glob(os.path.join(test_dir, "*.png")))
    print(f"  Test images: {len(images)}")
    
    os.makedirs(result_img_dir, exist_ok=True)
    os.makedirs(best_dir, exist_ok=True)
    
    # Process all images
    print(f"\n  Processing {len(images)} images...\n")
    
    results_data = []  # (path, num_detections, output_path)
    total_detections = 0
    total_empty = 0
    total_occupied = 0
    start_time = time.time()
    
    writer = None
    
    for i, img_path in enumerate(images, 1):
        frame = cv2.imread(img_path)
        if frame is None:
            continue
        
        # Run inference
        results = model(frame, conf=conf, imgsz=imgsz, verbose=False)
        
        boxes = results[0].boxes
        num_det = len(boxes)
        total_detections += num_det
        
        # Count classes
        for box in boxes:
            name = model.names[int(box.cls[0])]
            if name == "space-empty":
                total_empty += 1
            else:
                total_occupied += 1
        
        # Draw premium annotations
        annotated, _ = draw_premium_detections(
            frame.copy(), boxes, model,
            frame_idx=i, total_frames=len(images)
        )
        
        # Save result image
        out_name = os.path.basename(img_path)
        out_path = os.path.join(result_img_dir, f"result_{out_name}")
        cv2.imwrite(out_path, annotated)
        
        results_data.append((img_path, num_det, out_path))
        
        # Initialize video writer on first frame
        if writer is None:
            h, w = annotated.shape[:2]
            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
            writer = cv2.VideoWriter(output_video, fourcc, 8, (w, h))
        
        # Write frame to video (resize if needed)
        if annotated.shape[:2] != (h, w):
            annotated = cv2.resize(annotated, (w, h))
        writer.write(annotated)
        
        if i % 50 == 0 or i == len(images):
            elapsed = time.time() - start_time
            fps = i / elapsed
            print(f"  [{i:>4}/{len(images)}] {num_det:>3} detections | "
                  f"{fps:.1f} img/s | {total_detections} total")
    
    if writer:
        writer.release()
    
    elapsed = time.time() - start_time
    
    # Sort by detection count and save top 10 best samples
    results_data.sort(key=lambda x: x[1], reverse=True)
    print(f"\n  Saving top 10 best detection images to {best_dir}/...")
    for rank, (_, count, path) in enumerate(results_data[:10], 1):
        src = cv2.imread(path)
        dst = os.path.join(best_dir, f"top{rank}_{count}det_{os.path.basename(path)}")
        cv2.imwrite(dst, src)
        print(f"    #{rank}: {count} detections → {dst}")
    
    # Summary
    video_size = os.path.getsize(output_video) / 1024 / 1024
    
    print(f"\n{'=' * 60}")
    print(f"  RESULTS SUMMARY")
    print(f"{'=' * 60}")
    print(f"  Images processed:  {len(images)}")
    print(f"  Total detections:  {total_detections}")
    print(f"  Avg per image:     {total_detections / len(images):.1f}")
    print(f"  Space-empty:       {total_empty}")
    print(f"  Space-occupied:    {total_occupied}")
    print(f"  Processing time:   {elapsed:.1f}s ({len(images)/elapsed:.1f} img/s)")
    print(f"  Result images:     {result_img_dir}/ ({len(images)} files)")
    print(f"  Best samples:      {best_dir}/ (10 files)")
    print(f"  Result video:      {output_video} ({video_size:.1f} MB)")
    print(f"{'=' * 60}\n")


if __name__ == "__main__":
    main()
