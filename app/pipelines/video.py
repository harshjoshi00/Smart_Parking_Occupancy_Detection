"""
Video processing pipeline — detect objects frame-by-frame and write annotated output.
"""

import cv2
import os
import time
from ..detector import YOLODetector
from ..tracker import CentroidTracker
from ..visualizer import Visualizer
from ..parking import ParkingManager
from .. import config


def run(input_path, output_path=None, model_path=None, use_tracker=True,
        max_frames=None, show_preview=False):
    """
    Process a video file: detect → track → annotate → save.

    Args:
        input_path:   Path to input video.
        output_path:  Path for annotated output video (auto-generated if None).
        model_path:   YOLO model weights path (uses config default if None).
        use_tracker:  Enable object tracking for consistent IDs.
        max_frames:   Stop after N frames (None = process all).
        show_preview: Show live preview window during processing.
    """
    # ── Open video ──────────────────────────────────────────────
    print("=" * 60)
    print("  YOLO VIDEO DETECTION PIPELINE")
    print("=" * 60)

    cap = cv2.VideoCapture(input_path)
    if not cap.isOpened():
        print(f"[ERROR] Cannot open video: {input_path}")
        return

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = total_frames / fps if fps > 0 else 0

    if max_frames:
        total_frames = min(total_frames, max_frames)

    print(f"\n  Input:      {input_path}")
    print(f"  Resolution: {width}x{height}")
    print(f"  FPS: {fps:.1f} | Frames: {total_frames} | Duration: {duration:.1f}s")

    # ── Init components ─────────────────────────────────────────
    detector = YOLODetector(model_path=model_path)
    tracker = CentroidTracker() if use_tracker else None
    viz = Visualizer()
    
    # Init Parking Manager
    parking_slots_config = config.PARKING_SLOTS if hasattr(config, "PARKING_SLOTS") else []
    max_empty_frames = config.PARKING_MAX_EMPTY_FRAMES if hasattr(config, "PARKING_MAX_EMPTY_FRAMES") else 10
    parking_manager = ParkingManager(parking_slots_config, max_empty_frames)

    # ── Output writer ───────────────────────────────────────────
    if output_path is None:
        os.makedirs(config.OUTPUT_DIR, exist_ok=True)
        base = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(config.OUTPUT_DIR, f"{base}_detected.mp4")

    # Ensure output directory exists
    out_dir = os.path.dirname(output_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)

    fourcc = cv2.VideoWriter_fourcc(*config.VIDEO_CODEC)
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    print(f"  Output:     {output_path}")
    print(f"  Tracker:    {'ON' if use_tracker else 'OFF'}")
    print(f"\n  Processing {total_frames} frames...\n")

    # ── Frame loop ──────────────────────────────────────────────
    frame_idx = 0
    start_time = time.time()
    log_interval = max(1, total_frames // 40)

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        if max_frames and frame_idx >= max_frames:
            break

        # 1. Detect
        detections = detector.detect(frame)

        # 2. Track (optional)
        tracked = tracker.update(detections) if tracker else None

        # 3. Process Parking Slots (use tracked objects so history is preserved!)
        active_objects = list(tracked.values()) if tracked else detections
        slots = parking_manager.update(active_objects)

        # 4. Annotate
        annotated = frame.copy()
        viz.draw_parking_slots(annotated, slots)
        viz.draw_detections(annotated, detections, tracked_ids=tracked)
        
        parking_stats = parking_manager.get_stats() if parking_slots_config else None
        viz.draw_hud(annotated, detections, frame_idx + 1, total_frames, extra_info=parking_stats)

        # 4. Write
        out.write(annotated)
        frame_idx += 1

        # 5. Preview
        if show_preview:
            preview = cv2.resize(annotated, (min(width, 1280), min(height, 720)))
            cv2.imshow("YOLO Detection", preview)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                print("\n  [!] Preview closed by user.")
                break

        # 6. Console progress
        if frame_idx % log_interval == 0 or frame_idx == 1:
            elapsed = time.time() - start_time
            fps_actual = frame_idx / elapsed if elapsed > 0 else 0
            eta = (total_frames - frame_idx) / fps_actual if fps_actual > 0 else 0
            pct = frame_idx / total_frames * 100
            bar_len = 30
            filled = int(bar_len * frame_idx / total_frames)
            bar = "█" * filled + "░" * (bar_len - filled)
            print(f"  [{bar}] {pct:5.1f}% | {len(detections)} objects "
                  f"| {fps_actual:.1f} FPS | ETA: {eta:.0f}s")

    # ── Cleanup ─────────────────────────────────────────────────
    cap.release()
    out.release()
    if show_preview:
        cv2.destroyAllWindows()

    elapsed_total = time.time() - start_time
    print(f"\n{'=' * 60}")
    print(f"  DONE")
    print(f"{'=' * 60}")
    print(f"  Frames:  {frame_idx}")
    print(f"  Time:    {elapsed_total:.1f}s ({elapsed_total / 60:.1f} min)")
    print(f"  Avg FPS: {frame_idx / elapsed_total:.1f}" if elapsed_total > 0 else "")
    print(f"  Saved:   {os.path.abspath(output_path)}\n")
