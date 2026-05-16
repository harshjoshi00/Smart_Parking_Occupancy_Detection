import numpy as np


def get_center(box):
    """Get the center (x, y) coordinates of a bounding box."""
    return ((box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0)

def center_in_box(center, box):
    """Check if a center point lies within a bounding box."""
    return box[0] <= center[0] <= box[2] and box[1] <= center[1] <= box[3]

def check_occupancy(car_box, slot_box, min_overlap_ratio=0.45):
    """
    Highly accurate check for parking slots. 
    Returns True if either the car center is in the slot, OR 
    if the car covers at least `min_overlap_ratio` of the slot's total area.
    """
    if center_in_box(get_center(car_box), slot_box):
        return True
        
    xA = max(car_box[0], slot_box[0])
    yA = max(car_box[1], slot_box[1])
    xB = min(car_box[2], slot_box[2])
    yB = min(car_box[3], slot_box[3])
    
    interArea = max(0, xB - xA) * max(0, yB - yA)
    slotArea = (slot_box[2] - slot_box[0]) * (slot_box[3] - slot_box[1])
    
    if slotArea > 0 and (interArea / slotArea) > min_overlap_ratio:
        return True
        
    return False

class ParkingSlot:
    """Represents a single parking slot and tracking its occupancy status."""
    
    def __init__(self, slot_id, bbox, max_empty_frames=10):
        self.slot_id = slot_id
        self.bbox = bbox # (x1, y1, x2, y2)
        
        # State tracking
        self.is_occupied = False
        self.empty_frames_count = 0
        self.max_empty_frames = max_empty_frames

    def update(self, car_bboxes):
        """Update slot status based on detected car bounding boxes."""
        occupied_now = False
        
        for car_box in car_bboxes:
            # Check using highly robust intersection-over-slot-area or center mapping
            if check_occupancy(car_box, self.bbox):
                occupied_now = True
                break
                
        if occupied_now:
            # Car detected: instantly mark occupied and reset empty counter
            self.is_occupied = True
            self.empty_frames_count = 0
        else:
            # No car detected: apply temporal smoothing/delay
            self.empty_frames_count += 1
            if self.empty_frames_count >= self.max_empty_frames:
                self.is_occupied = False

class ParkingManager:
    """Manages all parking slots and processes full detection results."""
    
    def __init__(self, slot_configs, max_empty_frames=10):
        """
        Args:
            slot_configs: List of dictionaries [{'id': ..., 'bbox': (x1,y1,x2,y2)}, ...]
            max_empty_frames: Delay before marking slot as Empty (to avoid flickering)
        """
        self.slots = [
            ParkingSlot(s['id'], s['bbox'], max_empty_frames) 
            for s in slot_configs
        ]
        
    def update(self, tracked_items):
        """
        Update all slots from currently tracked items.
        
        Args:
            tracked_items: List of Detection objects (preferably from a tracker to maintain IDs over time)
        """
        # Filter for car-like classes. The YOLO detector overrides to 'Car Detection'.
        # We also include standard COCO car, truck, bus names just in case.
        car_classes = {"car", "truck", "bus", "Car Detection"}
        car_bboxes = [d.bbox for d in tracked_items if d.class_name in car_classes]
        
        for slot in self.slots:
            slot.update(car_bboxes)
            
        return self.slots

    def get_stats(self):
        """Return counts of available and occupied slots."""
        total = len(self.slots)
        occupied = sum(1 for s in self.slots if s.is_occupied)
        available = total - occupied
        return {
            "Total Slots": total,
            "Occupied": occupied,
            "Available": available
        }
