"""
Fast visualization utilities for drawing detections, tracked IDs, and HUD overlay.
"""

import cv2
import time
from . import config


class Visualizer:
    """
    Annotates frames with bounding boxes, labels, tracking IDs, and a HUD overlay.

    Usage:
        viz = Visualizer()
        frame = viz.draw_detections(frame, detections)
        frame = viz.draw_hud(frame, detections, frame_idx, total_frames)
    """

    def __init__(self):
        self.font = cv2.FONT_HERSHEY_SIMPLEX
        self._start_time = time.time()
        self._frame_count = 0

    def draw_detections(self, frame, detections, tracked_ids=None):
        """
        Draw bounding boxes and labels on frame.

        Args:
            frame: BGR image (modified in-place).
            detections: list of Detection objects.
            tracked_ids: optional dict {obj_id: Detection} from tracker.
        """
        if tracked_ids:
            for obj_id, det in tracked_ids.items():
                self._draw_box(frame, det, obj_id=obj_id)
        else:
            for det in detections:
                self._draw_box(frame, det)
        return frame

    def draw_parking_slots(self, frame, slots):
        """
        Draw parking slots overlay (Red=Occupied, Green=Empty).
        """
        overlay = frame.copy()
        
        for slot in slots:
            x1, y1, x2, y2 = slot.bbox
            if slot.is_occupied:
                color = (0, 0, 255) # Red
                text = "Occupied"
                text_color = (255, 255, 255)
            else:
                color = (0, 255, 0) # Green
                text = "Available"
                text_color = (0, 0, 0)
                
            # Draw semi-transparent rectangle
            cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
            # Draw outline border
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            
            # Text background
            font_scale = 0.50
            thick = 1
            (tw, th), _ = cv2.getTextSize(text, self.font, font_scale, thick)
            cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
            # Text
            cv2.putText(frame, text, (x1 + 3, y1 - 4), self.font, font_scale, text_color, thick)
                        
        # Apply transparency to overlaid rectangles
        alpha = 0.35
        cv2.addWeighted(overlay, alpha, frame, 1 - alpha, 0, frame)
        return frame

    def draw_hud(self, frame, detections, frame_idx=0, total_frames=0, extra_info=None):
        """
        Draw a compact HUD panel in the top-left corner.

        Args:
            frame: BGR image.
            detections: list of Detection objects.
            frame_idx: current frame number (1-based).
            total_frames: total frame count.
            extra_info: optional dict of extra key-value pairs to display.
        """
        h, w = frame.shape[:2]
        scale = max(1.0, w / 1920)
        pad = int(12 * scale)
        font_s = 0.50 * scale
        font_l = 0.70 * scale
        thick = max(1, int(1.5 * scale))
        line_h = int(24 * scale)

        # Count classes
        class_counts = {}
        for det in detections:
            class_counts[det.class_name] = class_counts.get(det.class_name, 0) + 1

        # Compute FPS
        self._frame_count += 1
        elapsed = time.time() - self._start_time
        fps = self._frame_count / elapsed if elapsed > 0 else 0

        # HUD dimensions
        num_lines = 4 + min(len(class_counts), 6)
        if extra_info:
            num_lines += len(extra_info)
        hud_w = int(300 * scale)
        hud_h = pad * 2 + line_h * num_lines + int(20 * scale)

        # Semi-transparent background
        overlay = frame.copy()
        cv2.rectangle(overlay, (pad, pad), (pad + hud_w, pad + hud_h), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)
        cv2.rectangle(frame, (pad, pad), (pad + hud_w, pad + hud_h), (80, 80, 80), 1)

        x = pad + int(10 * scale)
        y = pad + int(24 * scale)

        # Title
        cv2.putText(frame, "YOLO DETECTOR", (x, y), self.font, font_l,
                    (0, 220, 255), max(1, int(2 * scale)))
        y += int(line_h * 1.2)

        # Separator
        cv2.line(frame, (x, y - int(6 * scale)),
                 (pad + hud_w - int(10 * scale), y - int(6 * scale)),
                 (70, 70, 70), 1)

        # Total objects
        cv2.putText(frame, f"Objects: {len(detections)}", (x, y), self.font,
                    font_s, (255, 255, 255), thick)
        y += line_h

        # Class breakdown (top 6)
        for cls_name, count in sorted(class_counts.items(), key=lambda kv: -kv[1])[:6]:
            cv2.putText(frame, f"  {cls_name}: {count}", (x, y), self.font,
                        font_s * 0.9, (180, 180, 180), thick)
            y += int(line_h * 0.85)

        y += int(4 * scale)

        # Extra info
        if extra_info:
            for key, val in extra_info.items():
                cv2.putText(frame, f"{key}: {val}", (x, y), self.font,
                            font_s, (200, 200, 200), thick)
                y += line_h

        # Progress bar (if processing video)
        if total_frames > 0:
            progress = frame_idx / max(total_frames, 1)
            bar_w = hud_w - int(20 * scale)
            bar_h = int(10 * scale)
            cv2.rectangle(frame, (x, y), (x + bar_w, y + bar_h), (50, 50, 50), -1)
            cv2.rectangle(frame, (x, y), (x + int(bar_w * progress), y + bar_h),
                          (0, 200, 0), -1)
            y += bar_h + int(6 * scale)

        # FPS + frame counter
        info = f"FPS: {fps:.1f}"
        if total_frames > 0:
            info += f"  |  {frame_idx}/{total_frames}"
        cv2.putText(frame, info, (x, y + int(10 * scale)), self.font,
                    font_s * 0.85, (140, 140, 140), thick)

        return frame

    def _draw_box(self, frame, det, obj_id=None):
        """Draw a single bounding box with label."""
        x1, y1, x2, y2 = det.bbox
        color = config.CLASS_COLORS[det.class_id % len(config.CLASS_COLORS)]

        # Box
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

        # Label
        if obj_id is not None:
            label = f"#{obj_id} {det.class_name} {det.confidence:.0%}"
        else:
            label = f"{det.class_name} {det.confidence:.0%}"

        font_scale = 0.50
        thick = 1
        (tw, th), _ = cv2.getTextSize(label, self.font, font_scale, thick)

        # Label background
        cv2.rectangle(frame, (x1, y1 - th - 8), (x1 + tw + 6, y1), color, -1)
        cv2.putText(frame, label, (x1 + 3, y1 - 4), self.font, font_scale,
                    (0, 0, 0), thick)
