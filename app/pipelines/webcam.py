"""
Webcam live detection pipeline — real-time object detection with display window.
"""

import cv2
from ..detector import YOLODetector
from ..tracker import CentroidTracker
from ..visualizer import Visualizer


def run(camera_id=0, model_path=None, use_tracker=True):
    """
    Run real-time YOLO detection on webcam feed.

    Args:
        camera_id:   Camera device index (default 0).
        model_path:  YOLO model weights path.
        use_tracker: Enable object tracking.

    Press 'q' to quit the live window.
    """
    print("=" * 60)
    print("  YOLO WEBCAM DETECTION (press 'q' to quit)")
    print("=" * 60)

    detector = YOLODetector(model_path=model_path)
    tracker = CentroidTracker() if use_tracker else None
    viz = Visualizer()

    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open camera {camera_id}")
        return

    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    print(f"\n  Camera {camera_id}: {width}x{height}")
    print(f"  Tracker: {'ON' if use_tracker else 'OFF'}")
    print(f"\n  Running... press 'q' to stop.\n")

    frame_idx = 0
    while True:
        ret, frame = cap.read()
        if not ret:
            print("[WARN] Failed to read frame, retrying...")
            continue

        # Detect
        detections = detector.detect(frame)

        # Track
        tracked = tracker.update(detections) if tracker else None

        # Annotate
        viz.draw_detections(frame, detections, tracked_ids=tracked)
        viz.draw_hud(frame, detections, extra_info={"Camera": camera_id})

        # Display
        cv2.imshow("YOLO Live Detection", frame)
        frame_idx += 1

        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n  Stopped after {frame_idx} frames.\n")
