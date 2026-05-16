"""
Lightweight centroid-based object tracker.
Assigns consistent IDs to objects across video frames.
"""

import numpy as np
from collections import OrderedDict
from . import config


class CentroidTracker:
    """
    Tracks detected objects by matching centroids across frames.

    Usage:
        tracker = CentroidTracker()
        tracked = tracker.update(detections)
        for obj_id, detection in tracked.items():
            print(f"Object {obj_id}: {detection.class_name}")
    """

    def __init__(self, max_disappeared=None, max_distance=None):
        self.max_disappeared = max_disappeared or config.MAX_DISAPPEARED
        self.max_distance = max_distance or config.MAX_TRACK_DISTANCE
        self.next_id = 0
        self.objects = OrderedDict()       # id -> detection
        self.centroids = OrderedDict()     # id -> (cx, cy)
        self.disappeared = OrderedDict()   # id -> frame count

    def update(self, detections):
        """
        Update tracker with new frame detections.

        Args:
            detections: list of Detection objects from YOLODetector.

        Returns:
            OrderedDict of {object_id: Detection} for currently tracked objects.
        """
        # No detections — mark all existing objects as disappeared
        if len(detections) == 0:
            for obj_id in list(self.disappeared.keys()):
                self.disappeared[obj_id] += 1
                if self.disappeared[obj_id] > self.max_disappeared:
                    self._deregister(obj_id)
            return self.objects

        # Compute centroids for new detections
        input_centroids = []
        for det in detections:
            x1, y1, x2, y2 = det.bbox
            cx = (x1 + x2) / 2.0
            cy = (y1 + y2) / 2.0
            input_centroids.append((cx, cy))

        input_centroids = np.array(input_centroids)

        # If no existing tracked objects, register all
        if len(self.objects) == 0:
            for i, det in enumerate(detections):
                self._register(det, input_centroids[i])
            return self.objects

        # Match existing objects to new detections by closest centroid
        obj_ids = list(self.centroids.keys())
        obj_cents = np.array(list(self.centroids.values()))

        # Compute distance matrix
        dist = np.linalg.norm(obj_cents[:, np.newaxis] - input_centroids[np.newaxis], axis=2)

        # Greedy matching: sort by distance, assign closest pairs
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

        # Handle unmatched existing objects
        unused_rows = set(range(len(obj_ids))) - used_rows
        for row in unused_rows:
            obj_id = obj_ids[row]
            self.disappeared[obj_id] += 1
            if self.disappeared[obj_id] > self.max_disappeared:
                self._deregister(obj_id)

        # Handle unmatched new detections — register as new objects
        unused_cols = set(range(len(detections))) - used_cols
        for col in unused_cols:
            self._register(detections[col], input_centroids[col])

        return self.objects

    def reset(self):
        """Reset tracker state."""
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
