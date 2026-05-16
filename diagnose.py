"""
Diagnostic script: See exactly what YOLO11x detects on drone footage.
Shows ALL classes, saves annotated debug frames.
"""
import cv2
import sys
import os
import numpy as np
from ultralytics import YOLO
import torch

project_root = os.path.dirname(os.path.abspath(__file__))
video_path = "src/DJI_0012.MOV"

print("=" * 60)
print("  DETECTION DIAGNOSTIC")
print("=" * 60)

# Open video
cap = cv2.VideoCapture(video_path)
total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
print(f"Video: {w}x{h}, {total_frames} frames")

# Load model
device = 'cuda' if torch.cuda.is_available() else 'cpu'
print(f"Device: {device}")
model = YOLO('yolo11x.pt')
model.to(device)

# COCO class names
COCO_NAMES = model.names

# ── Test 1: Run on FULL frame (no tiling) at different sizes ──
print("\n--- TEST 1: Full frame, no tiling ---")
cap.set(cv2.CAP_PROP_POS_FRAMES, 500)  # skip to a frame with traffic
ret, frame = cap.read()

for imgsz in [640, 1280, 1920]:
    results = model(frame, verbose=False, imgsz=imgsz, conf=0.1, device=device)
    all_dets = []
    for r in results:
        for box in r.boxes:
            cls_id = int(box.cls[0])
            conf = float(box.conf[0])
            all_dets.append((COCO_NAMES[cls_id], conf, cls_id))
    
    # Count by class
    class_counts = {}
    for name, conf, _ in all_dets:
        if name not in class_counts:
            class_counts[name] = {'count': 0, 'confs': []}
        class_counts[name]['count'] += 1
        class_counts[name]['confs'].append(conf)
    
    print(f"\n  imgsz={imgsz}: {len(all_dets)} total detections")
    for name, info in sorted(class_counts.items(), key=lambda x: -x[1]['count']):
        avg_conf = sum(info['confs']) / len(info['confs'])
        print(f"    {name:15s}: {info['count']:3d} (avg conf: {avg_conf:.2f})")

# ── Test 2: Tiled inference at different tile sizes ──
print("\n--- TEST 2: Tiled inference (with overlap) ---")
for tile_size in [640, 800, 1024]:
    step = int(tile_size * 0.7)
    all_dets = []
    tile_count = 0
    
    for y in range(0, h, step):
        for x in range(0, w, step):
            x2 = min(x + tile_size, w)
            y2 = min(y + tile_size, h)
            x1 = max(0, x2 - tile_size)
            y1 = max(0, y2 - tile_size)
            tile = frame[y1:y2, x1:x2]
            tile_count += 1
            
            results = model(tile, verbose=False, imgsz=640, conf=0.15, device=device)
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    all_dets.append((COCO_NAMES[cls_id], conf, cls_id))
    
    class_counts = {}
    for name, conf, _ in all_dets:
        if name not in class_counts:
            class_counts[name] = {'count': 0, 'confs': []}
        class_counts[name]['count'] += 1
        class_counts[name]['confs'].append(conf)
    
    vehicle_count = sum(v['count'] for k, v in class_counts.items() 
                        if k in ['car', 'motorcycle', 'bus', 'truck'])
    
    print(f"\n  tile={tile_size}, tiles={tile_count}: {len(all_dets)} total, {vehicle_count} vehicles")
    for name, info in sorted(class_counts.items(), key=lambda x: -x[1]['count'])[:10]:
        avg_conf = sum(info['confs']) / len(info['confs'])
        print(f"    {name:15s}: {info['count']:3d} (avg conf: {avg_conf:.2f})")

# ── Test 3: Save debug image with ALL detections drawn ──
print("\n--- TEST 3: Saving debug image ---")
# Use tiled with best settings
step = int(800 * 0.7)
all_boxes = []
for y in range(0, h, step):
    for x in range(0, w, step):
        x2 = min(x + 800, w)
        y2 = min(y + 800, h)
        x1 = max(0, x2 - 800)
        y1 = max(0, y2 - 800)
        tile = frame[y1:y2, x1:x2]
        
        results = model(tile, verbose=False, imgsz=640, conf=0.10, device=device)
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                all_boxes.append((bx1+x1, by1+y1, bx2+x1, by2+y1, conf, cls_id))

# Draw ALL detections on frame
debug_frame = frame.copy()
vehicle_classes = [2, 3, 5, 7]
vehicle_count = 0
other_count = 0

for (bx1, by1, bx2, by2, conf, cls_id) in all_boxes:
    name = COCO_NAMES[int(cls_id)]
    if int(cls_id) in vehicle_classes:
        color = (0, 255, 0)  # green for vehicles
        vehicle_count += 1
    else:
        color = (0, 0, 255)  # red for non-vehicles
        other_count += 1
    
    cv2.rectangle(debug_frame, (int(bx1), int(by1)), (int(bx2), int(by2)), color, 2)
    label = f"{name} {conf:.2f}"
    cv2.putText(debug_frame, label, (int(bx1), int(by1)-5), 
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

cv2.imwrite("debug_detections.jpg", debug_frame)
print(f"  Saved debug_detections.jpg ({vehicle_count} vehicles, {other_count} others)")
print(f"  Open this image to visually verify what the model sees!")

cap.release()
print("\nDiagnostic complete.")
