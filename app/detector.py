"""
YOLO Object Detector — wraps Ultralytics YOLO for fast, general-purpose detection.
Supports all 80 COCO classes with optional class filtering and tiled inference.
"""

from ultralytics import YOLO
import numpy as np
import torch
from . import config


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

    Usage:
        detector = YOLODetector()
        detections = detector.detect(frame)
        for d in detections:
            print(d.class_name, d.confidence, d.bbox)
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

        # Use model's own class names (works for both COCO and fine-tuned models)
        self.class_names = self.model.names.copy()  # dict: {0: 'name', 1: 'name', ...}
        
        # Override common false positive classes from drone views to "Car Detection"
        for k, v in self.class_names.items():
            if v in ["cell phone", "remote", "suitcase", "book", "laptop", "mouse", "keyboard", "car", "truck", "bus"]:
                self.class_names[k] = "Car Detection"

        print(f"[Detector] conf={self.conf}, iou={self.iou}, img_size={self.img_size}")
        print(f"[Detector] Classes: {list(self.class_names.values())}")
        if self.filter_classes:
            names = [self.class_names.get(c, f'cls_{c}') for c in self.filter_classes]
            print(f"[Detector] Filtering: {names}")
        if self.enable_tiling:
            print(f"[Detector] Tiling ON: {self.tile_size}px, overlap={self.tile_overlap}")

    # ── Public API ──────────────────────────────────────────────

    def detect(self, frame):
        """
        Run detection on a BGR frame.
        Returns list of Detection objects.
        """
        if self.enable_tiling:
            return self._detect_tiled(frame)
        return self._detect_single(frame)

    # ── Internal ────────────────────────────────────────────────

    def _detect_single(self, frame):
        """Standard single-pass inference."""
        results = self.model(
            frame,
            verbose=False,
            imgsz=self.img_size,         
            conf=self.conf,          
            iou=self.iou,            
            device=self.device,
            max_det=config.MAX_DETECTIONS,        
            half=True if self.device == "cuda" else False,
            augment=True,
        )
        return self._parse_results(results)

    def _detect_tiled(self, frame):
        """Sliced/tiled inference for high-resolution inputs."""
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
                augment=True,
            )
            # Offset boxes to global coordinates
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

        # Global NMS to merge overlapping tile detections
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
        """Convert Ultralytics results to Detection objects."""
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
        """Generate overlapping tile coordinates."""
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
        """Apply Non-Maximum Suppression."""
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
