"""
YOLO Object Detection App
=========================
Consolidated script containing configuration, detector, tracker, visualizer,
and pipelines for Video, Image, and Webcam detection.

Usage:
    python yolo_app.py video  --input video.mp4
    python yolo_app.py image  --input image.jpg
    python yolo_app.py webcam --camera 0
"""

import argparse
import sys
import os
import time
import glob
import colorsys
import numpy as np
import cv2
import torch
from collections import OrderedDict
from ultralytics import YOLO

# ── CONFIGURATION ─────────────────────────────────────────────────────────────

def _generate_colors(n):
    """Generate n visually distinct BGR colors."""
    colors = []
    for i in range(n):
        hue = i / n
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        colors.append((int(b * 255), int(g * 255), int(r * 255)))
    return colors

class config:
    # ── Model ────────────────────────────────────────────────────────
    MODEL_PATH = "yolo11x.pt"               # Default to most accurate model
    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

    # ── Inference ────────────────────────────────────────────────────
    CONF_THRESHOLD = 0.15                    # Lower confidence to capture more objects
    IOU_THRESHOLD = 0.45                     # NMS IoU threshold
    IMG_SIZE = 1280                          # Inference resolution
    MAX_DETECTIONS = 500                     # Max detections per frame (increased)

    # ── Tiled Inference ──────────────────────────────────────────────
    ENABLE_TILING = True
    TILE_SIZE = 1280                         # Larger tiles
    TILE_OVERLAP = 0.35                      # More overlap for better edge detection

    # ── Tracker ──────────────────────────────────────────────────────
    MAX_DISAPPEARED = 15
    MAX_TRACK_DISTANCE = 80

    # ── Class Filtering ──────────────────────────────────────────────
    FILTER_CLASSES = None  # e.g. [0, 2] for person, car

    # ── COCO Class Names ─────────────────────────────────────────────
    COCO_NAMES = [
        "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train",
        "truck", "boat", "traffic light", "fire hydrant", "stop sign",
        "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep",
        "cow", "elephant", "bear", "zebra", "giraffe", "backpack", "umbrella",
        "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard",
        "sports ball", "kite", "baseball bat", "baseball glove", "skateboard",
        "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork",
        "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
        "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair",
        "couch", "potted plant", "bed", "dining table", "toilet", "tv",
        "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase",
        "scissors", "teddy bear", "hair drier", "toothbrush",
    ]

    # ── Visualization ────────────────────────────────────────────────
    CLASS_COLORS = _generate_colors(len(COCO_NAMES))

    # ── Output ───────────────────────────────────────────────────────
    OUTPUT_DIR = "output"
    VIDEO_CODEC = "mp4v"

    # ── Fine-tuned Model ─────────────────────────────────────────────
    FINETUNED_MODEL_PATH = "runs/detect/parking_detector26/weights/best.pt"
    PARKING_CLASSES = ["space-empty", "space-occupied"]


# ── DETECTOR ──────────────────────────────────────────────────────────────────

class Detection:
    """Single detection result."""
    __slots__ = ("bbox", "confidence", "class_id", "class_name")

    def __init__(self, bbox, confidence, class_id, class_name):
        self.bbox = bbox              # (x1, y1, x2, y2) ints
        self.confidence = confidence  # float 0-1
        self.class_id = class_id      # int
        self.class_name = class_name  # str

    def __repr__(self):
        return (f"Detection({self.class_name}, conf={self.confidence:.2f}, "
                f"bbox={self.bbox})")


class YOLODetector:
    """
    High-performance YOLO detector with optional tiled inference.
    """
    def __init__(
        self,
        model_path=None,
        conf=None,
        iou=None,
        img_size=None,
        device=None,
        filter_classes=None,
        enable_tiling=None,
        tile_size=None,
        tile_overlap=None,
    ):
        self.model_path = model_path or config.MODEL_PATH
        self.conf = conf if conf is not None else config.CONF_THRESHOLD
        self.iou = iou if iou is not None else config.IOU_THRESHOLD
        self.img_size = img_size or config.IMG_SIZE
        self.device = device or config.DEVICE
        self.filter_classes = filter_classes if filter_classes is not None else config.FILTER_CLASSES
        self.enable_tiling = enable_tiling if enable_tiling is not None else config.ENABLE_TILING
        self.tile_size = tile_size or config.TILE_SIZE
        self.tile_overlap = tile_overlap if tile_overlap is not None else config.TILE_OVERLAP

        # Load model
        print(f"[Detector] Loading {self.model_path} on {self.device}", end="")
        if self.device == "cuda":
            print(f" ({torch.cuda.get_device_name(0)})")
        else:
            print()

        self.model = YOLO(self.model_path)
        self.model.to(self.device)

        # Use model's own class names
        self.class_names = self.model.names.copy()
        
        # Override common false positive classes from drone views to "Car Detection"
        for k, v in self.class_names.items():
            if v in ["cell phone", "remote", "suitcase", "book", "laptop", "mouse", "keyboard", "car", "truck", "bus"]:
                self.class_names[k] = "Car Detection"

        print(f"[Detector] conf={self.conf}, iou={self.iou}, img_size={self.img_size}")
        if self.filter_classes:
            names = [self.class_names.get(c, f'cls_{c}') for c in self.filter_classes]
            print(f"[Detector] Filtering: {names}")
        if self.enable_tiling:
            print(f"[Detector] Tiling ON: {self.tile_size}px, overlap={self.tile_overlap}")

    def detect(self, frame):
        """Run detection on a BGR frame."""
        if self.enable_tiling:
            return self._detect_tiled(frame)
        return self._detect_single(frame)

    def _detect_single(self, frame):
        results = self.model(
            frame,
            verbose=False,
            imgsz=self.img_size,
            conf=self.conf,
            iou=self.iou,
            device=self.device,
            max_det=config.MAX_DETECTIONS,
            half=True if self.device == "cuda" else False,
            augment=True,  # Enable Test Time Augmentation
        )
        return self._parse_results(results)

    def _detect_tiled(self, frame):
        h, w = frame.shape[:2]
        tiles = self._get_tiles(h, w)
        raw_detections = []

        for tx1, ty1, tx2, ty2 in tiles:
            tile = frame[ty1:ty2, tx1:tx2]
            results = self.model(
                tile,
                verbose=False,
                imgsz=self.img_size,
                conf=self.conf,
                iou=self.iou,
                device=self.device,
                max_det=config.MAX_DETECTIONS,
                augment=True,  # Enable TTA for tiles too
            )
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    if self.filter_classes and cls_id not in self.filter_classes:
                        continue
                    bx1, by1, bx2, by2 = box.xyxy[0].tolist()
                    raw_detections.append([
                        bx1 + tx1, by1 + ty1,
                        bx2 + tx1, by2 + ty1,
                        float(box.conf[0]),
                        cls_id,
                    ])

        raw_detections = self._nms(raw_detections)
        return [
            Detection(
                bbox=(int(d[0]), int(d[1]), int(d[2]), int(d[3])),
                confidence=d[4],
                class_id=int(d[5]),
                class_name=self.class_names.get(int(d[5]), f'cls_{int(d[5])}'),
            )
            for d in raw_detections
        ]

    def _parse_results(self, results):
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                if self.filter_classes and cls_id not in self.filter_classes:
                    continue
                x1, y1, x2, y2 = box.xyxy[0].tolist()
                detections.append(Detection(
                    bbox=(int(x1), int(y1), int(x2), int(y2)),
                    confidence=float(box.conf[0]),
                    class_id=cls_id,
                    class_name=self.class_names.get(cls_id, f'cls_{cls_id}'),
                ))
        return detections

    def _get_tiles(self, h, w):
        step = int(self.tile_size * (1 - self.tile_overlap))
        tiles = []
        for y in range(0, h, step):
            for x in range(0, w, step):
                x2 = min(x + self.tile_size, w)
                y2 = min(y + self.tile_size, h)
                x1 = max(0, x2 - self.tile_size)
                y1 = max(0, y2 - self.tile_size)
                tiles.append((x1, y1, x2, y2))
        return tiles

    def _nms(self, detections, iou_thresh=None):
        if not detections:
            return []
        iou_thresh = iou_thresh or self.iou
        dets = np.array(detections)
        x1, y1, x2, y2 = dets[:, 0], dets[:, 1], dets[:, 2], dets[:, 3]
        scores = dets[:, 4]
        areas = (x2 - x1) * (y2 - y1)
        order = scores.argsort()[::-1]

        keep = []
        while order.size > 0:
            i = order[0]
            keep.append(i)
            xx1 = np.maximum(x1[i], x1[order[1:]])
            yy1 = np.maximum(y1[i], y1[order[1:]])
            xx2 = np.minimum(x2[i], x2[order[1:]])
            yy2 = np.minimum(y2[i], y2[order[1:]])
            w = np.maximum(0.0, xx2 - xx1)
            h = np.maximum(0.0, yy2 - yy1)
            inter = w * h
            iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
            inds = np.where(iou <= iou_thresh)[0]
            order = order[inds + 1]

        return [detections[int(i)] for i in keep]


# ── TRACKER ───────────────────────────────────────────────────────────────────

class CentroidTracker:
    def __init__(self, max_disappeared=None, max_distance=None):
        self.max_disappeared = max_disappeared or config.MAX_DISAPPEARED
        self.max_distance = max_distance or config.MAX_TRACK_DISTANCE
        self.next_id = 0
        self.objects = OrderedDict()       # id -> detection
        self.centroids = OrderedDict()     # id -> (cx, cy)
        self.disappeared = OrderedDict()   # id -> frame count

    def update(self, detections):
        if len(detections) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self._deregister(obj_id)
            return self.objects

        input_centroids = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            input_centroids.append((cx, cy))
        input_centroids = np.array(input_centroids)

        if len(self.objects) == 0:
            for i, det in enumerate(detections):
                self._register(det, input_centroids[i])
            return self.objects

        obj_ids = list(self.centroids.keys())
        obj_cents = np.array(list(self.centroids.values()))
        dist = np.linalg.norm(obj_cents[:, np.newaxis] - input_centroids[np.newaxis], axis=2)
        rows = dist.min(axis=1).argsort()
        cols = dist.argmin(axis=1)[rows]

        used_rows = set()
        used_cols = set()

        for row, col in zip(rows, cols):
            if row in used_rows or col in used_cols:
                continue
            if dist[row, col] > self.max_distance:
                continue

            obj_id = obj_ids[row]
            self.objects[obj_id] = detections[col]
            self.centroids[obj_id] = tuple(input_centroids[col])
            self.disappeared[obj_id] = 0
            used_rows.add(row)
            used_cols.add(col)

        unused_rows = set(range(len(obj_ids))) - used_rows
        for row in unused_rows:
            obj_id = obj_ids[row]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self._deregister(obj_id)

        unused_cols = set(range(len(detections))) - used_cols
        for col in unused_cols:
            self._register(detections[col], input_centroids[col])

        return self.objects

    def reset(self):
        self.next_id = 0
        self.objects.clear()
        self.centroids.clear()
        self.disappeared.clear()

    def _register(self, detection, centroid):
        self.objects[self.next_id] = detection
        self.centroids[self.next_id] = tuple(centroid)
        self.disappeared[self.next_id] = 0
        self.next_id += 1

    def _deregister(self, obj_id):
        del self.objects[obj_id]
        del self.centroids[obj_id]
        del self.disappeared[obj_id]


# ── VISUALIZER ────────────────────────────────────────────────────────────────

class Visualizer:
    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self._start_time = time.time()
        self._frame_count = 0

    def draw_detections(self, frame, detections, tracked_ids=None):
        if tracked_ids:
            for obj_id, det in tracked_ids.items():
                self._draw_box(frame, det, obj_id=obj_id)
        else:
            for det in detections:
                self._draw_box(frame, det)
        return frame

    def draw_hud(self, frame, detections, frame_idx=0, total_frames=0, extra_info=None):
        h, w = frame.shape[:2]
        scale = max(1.0, w / 1920)
        pad = int(12 * scale)
        font_s = 0.50 * scale
        font_l = 0.70 * scale
        thick = max(1, int(1.5 * scale))
        line_h = int(24 * scale)

        class_counts = {}
        for det in detections:
            class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1

        self._frame_count += 1
        elapsed = time.time() - self._start_time
        fps = self._frame_count / elapsed if elapsed > 0 else 0

        num_lines = 4 + min(len(class_counts), 8)
        if extra_info: num_lines += len(extra_info)
        hud_w = int(300 * scale)
        hud_h = pad * 2 + line_h * num_lines + int(20 * scale)

        overlay = frame.copy()
        cv2.rectangle(overlay, (pad, pad), (pad + hud_w, pad + hud_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (pad, pad), (pad + hud_w, pad + hud_h), (80, 80, 80), 1)

        x = pad + int(10 * scale)
        y = pad + int(24 * scale)

        cv2.putText(frame, "YOLO DETECTOR", (x, y), self.font, font_l, (0, 220, 255), max(1, int(2 * scale)))
        y += int(line_h * 1.2)
        cv2.line(frame, (x, y - int(6 * scale)), (pad + hud_w - int(10 * scale), y - int(6 * scale)), (70, 70, 70), 1)

        cv2.putText(frame, f"Objects: {len(detections)}", (x, y), self.font, font_s, (255, 255, 255), thick)
        y += line_h

        for cls_name, count in sorted(class_counts.items(), key=lambda kv: -kv[1])[:8]:
            cv2.putText(frame, f"  {cls_name}: {count}", (x, y), self.font, font_s * 0.9, (180, 180, 180), thick)
            y += int(line_h * 0.85)
        y += int(4 * scale)

        if extra_info:
            for key, val in extra_info.items():
                cv2.putText(frame, f"{key}: {val}", (x, y), self.font, font_s, (200, 200, 200), thick)
                y += line_h

        if total_frames > 0:
            progress = frame_idx / max(total_frames, 1)
            bar_w = hud_w - int(20 * scale)
            bar_h = int(10 * scale)
            cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (50, 50, 50), -1)
            cv2.rectangle(frame, (x, y), (x + int(bar_w * progress), y + bar_h), (0, 200, 0), -1)
            y += bar_h + int(6 * scale)

        info = f"FPS: {fps:.1f}"
        if total_frames > 0: info += f"  |  {frame_idx}/{total_frames}"
        cv2.putText(frame, info, (x, y + int(10 * scale)), self.font, font_s * 0.85, (140, 140, 140), thick)

        return frame

    def _draw_box(self, frame, det, obj_id=None):
        x1, y1, x2, y2 = det.bbox
        color = config.CLASS_COLORS[det.class_id % len(config.CLASS_COLORS)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        
        if obj_id is not None:
            label = f"#{obj_id} {det.class_name} {det.confidence:.0%}"
        else:
            label = f"{det.class_name} {det.confidence:.0%}"
            
        font_scale = 0.50
        thick = 1
        (tw, th), _ = cv2.getTextSize(label, self.font, font_scale, thick)
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 4), self.font, font_scale, (0, 0, 0), thick)


# ── PIPELINES ─────────────────────────────────────────────────────────────────

def run_video_pipeline(input_path, output_path=None, model_path=None, use_tracker=True, max_frames=None, show_preview=False):
    print(f"Processing Video: {input_path}")
    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {input_path}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    if max_frames:
        total_frames = min(total_frames, max_frames)

    detector = YOLODetector(model_path=model_path)
    tracker = CentroidTracker() if use_tracker else None
    viz = Visualizer()

    if output_path is None:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        base = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(config.OUTPUT_DIR, f"{base}_detected.mp4")

    out = cv2.VideoWriter(output_path, cv2.VideoWriter_fourcc(*config.VIDEO_CODEC), fps, (width, height))
    
    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret or (max_frames and frame_idx >= max_frames):
            break

        detections = detector.detect(frame)
        tracked = tracker.update(detections) if tracker else None
        
        viz.draw_detections(frame, detections, tracked_ids=tracked)
        viz.draw_hud(frame, detections, frame_idx + 1, total_frames)
        
        out.write(frame)
        frame_idx += 1
        
        if show_preview:
            cv2.imshow("Preview", cv2.resize(frame, (1280, 720)))
            if cv2.waitKey(1) & 0xFF == ord('q'): break

    cap.release()
    out.release()
    cv2.destroyAllWindows()
    print(f"Saved to {output_path}")


def run_image_pipeline(input_path, output_path=None, model_path=None):
    print(f"Processing Image(s): {input_path}")
    detector = YOLODetector(model_path=model_path)
    viz = Visualizer()
    
    if os.path.isdir(input_path):
        files = glob.glob(os.path.join(input_path, "*.*"))
        images = [f for f in files if f.lower().endswith(('.jpg', '.png', '.jpeg'))]
    else:
        images = [input_path]

    if output_path is None:
        output_path = os.path.join(config.OUTPUT_DIR, "images")
    os.makedirs(output_path, exist_ok=True)

    for img_path in images:
        frame = cv2.imread(img_path)
        if frame is None: continue
        
        detections = detector.detect(frame)
        viz.draw_detections(frame, detections)
        viz.draw_hud(frame, detections)
        
        save_path = os.path.join(output_path, f"det_{os.path.basename(img_path)}")
        cv2.imwrite(save_path, frame)
        print(f"Saved {save_path}")


def run_webcam_pipeline(camera_id=0, model_path=None, use_tracker=True):
    print(f"Starting Webcam: {camera_id}")
    detector = YOLODetector(model_path=model_path)
    tracker = CentroidTracker() if use_tracker else None
    viz = Visualizer()
    
    cap = cv2.VideoCapture(camera_id)
    frame_idx = 0
    
    while True:
        ret, frame = cap.read()
        if not ret: break
        
        detections = detector.detect(frame)
        tracked = tracker.update(detections) if tracker else None
        
        viz.draw_detections(frame, detections, tracked_ids=tracked)
        viz.draw_hud(frame, detections, extra_info={"Cam": camera_id})
        
        cv2.imshow("Webcam", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'): break
        frame_idx += 1
        
    cap.release()
    cv2.destroyAllWindows()


# ── MAIN ENTRY POINT ──────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(prog="YOLO App", description="Unified YOLO Detection App")
    subparsers = parser.add_subparsers(dest="command", required=True)

    # Video
    p_video = subparsers.add_parser("video")
    p_video.add_argument("--input", "-i", required=True)
    p_video.add_argument("--output", "-o")
    p_video.add_argument("--model", "-m")
    p_video.add_argument("--max-frames", type=int)
    p_video.add_argument("--no-tracker", action="store_true")
    p_video.add_argument("--preview", action="store_true")

    # Image
    p_image = subparsers.add_parser("image")
    p_image.add_argument("--input", "-i", required=True)
    p_image.add_argument("--output", "-o")
    p_image.add_argument("--model", "-m")

    # Webcam
    p_webcam = subparsers.add_parser("webcam")
    p_webcam.add_argument("--camera", "-c", type=int, default=0)
    p_webcam.add_argument("--model", "-m")
    p_webcam.add_argument("--no-tracker", action="store_true")

    args = parser.parse_args()

    if args.command == "video":
        run_video_pipeline(args.input, args.output, args.model, not args.no_tracker, args.max_frames, args.preview)
    elif args.command == "image":
        run_image_pipeline(args.input, args.output, args.model)
    elif args.command == "webcam":
        run_webcam_pipeline(args.camera, args.model, not args.no_tracker)

if __name__ == "__main__":
    main()
