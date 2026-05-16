"""
Centralized configuration for the YOLO Object Detection pipeline.
All tunable parameters are defined here.
"""

import torch

# ── Model ────────────────────────────────────────────────────────
MODEL_PATH = "runs/detect/parking_detector26/weights/best.pt"               # Default model weights (YOLO26 Medium)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# ── Inference ────────────────────────────────────────────────────
CONF_THRESHOLD = 0.25                    # Minimum confidence to keep a detection
IOU_THRESHOLD = 0.45                     # NMS IoU threshold
IMG_SIZE = 1280                          # YOLO inference resolution
MAX_DETECTIONS = 300                     # Maximum detections per frame

# ── Tiled Inference (for high-res inputs) ────────────────────────
# Disabled by default for much faster real-time processing unless needed
ENABLE_TILING = False                    
TILE_SIZE = 1024
TILE_OVERLAP = 0.30
MAX_DETECTIONS = 500

# ── Tracker ──────────────────────────────────────────────────────
MAX_DISAPPEARED = 15                     # Frames before dropping a tracked object
MAX_TRACK_DISTANCE = 80                  # Max pixel distance to associate detections

# ── Class Filtering ──────────────────────────────────────────────
# Set to None to detect ALL 80 COCO classes.
# Or pass a list of class IDs to filter, e.g. [0, 2, 5, 7] for person, car, bus, truck.
FILTER_CLASSES = None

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

# ── Visualization Colors (BGR) ───────────────────────────────────
# Auto-generated distinct colors for each class
import colorsys

def _generate_colors(n):
    """Generate n visually distinct BGR colors."""
    colors = []
    for i in range(n):
        hue = i / n
        r, g, b = colorsys.hsv_to_rgb(hue, 0.85, 0.95)
        colors.append((int(b * 255), int(g * 255), int(r * 255)))
    return colors

CLASS_COLORS = _generate_colors(len(COCO_NAMES))

# ── Output ───────────────────────────────────────────────────────
OUTPUT_DIR = "output"
VIDEO_CODEC = "mp4v"

# ── Fine-tuned Model (PKLot Parking Dataset) ────────────────
FINETUNED_MODEL_PATH = "runs/detect/parking_detector26/weights/best.pt"
PARKING_CLASSES = ["space-empty", "space-occupied"]

# ── Parking Space Definitions ────────────────────────────────────
# List of predefined parking slots. These should typically be parsed from a config 
# or drawing tool, but some default examples are provided here for the pipeline.
PARKING_SLOTS = [
    {"id": 1, "bbox": (150, 200, 350, 400)},
    {"id": 2, "bbox": (400, 200, 600, 400)},
    {"id": 3, "bbox": (650, 200, 850, 400)},
    {"id": 4, "bbox": (900, 200, 1100, 400)}
]

# Delay before dropping the 'Occupied' status after a car moves, to prevent flickering.
PARKING_MAX_EMPTY_FRAMES = 30 
# Overlap threshold required for a bbox to be considered inside the slot
PARKING_IOU_THRESHOLD = 0.3

