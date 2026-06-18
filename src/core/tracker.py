"""
Object Tracking Module using ByteTrack
"""

import numpy as np
from typing import List, Dict, Tuple, Optional
from collections import defaultdict
import torch

from src.utils.logger import get_logger
from src.utils.constants import (
    TRACK_BUFFER,
    HIGH_THRESHOLD,
    LOW_THRESHOLD,
)

logger = get_logger(__name__)

try:
    from byte_tracker import ByteTrack as BaseByteTrack
except ImportError:
    logger.warning("ByteTrack not installed, using simplified tracker")
    BaseByteTrack = None


class Track:
    """Single track object"""
    
    def __init__(self, track_id: int):
        self.track_id = track_id
        self.detections = []  # List of detection boxes
        self.timestamps = []  # Frame indices
        self.is_confirmed = False
        self.time_since_update = 0
    
    def add_detection(self, detection_box: np.ndarray, frame_idx: int) -> None:
        """
        Add detection to track
        
        Args:
            detection_box: Detection box [x1, y1, x2, y2]
            frame_idx: Frame index
        """
        self.detections.append(detection_box)
        self.timestamps.append(frame_idx)
        self.time_since_update = 0
        
        # Confirm track after minimum detections
        if len(self.detections) >= 3:
            self.is_confirmed = True
    
    def get_latest_detection(self) -> Optional[np.ndarray]:
        """Get latest detection box"""
        return self.detections[-1] if self.detections else None
    
    def get_trajectory(self) -> List[np.ndarray]:
        """Get all detections in track"""
        return self.detections
    
    def get_centroid_trajectory(self) -> List[Tuple[float, float]]:
        """Get center points of all detections"""
        centroids = []
        for box in self.detections:
            x_center = (box[0] + box[2]) / 2
            y_center = (box[1] + box[3]) / 2
            centroids.append((x_center, y_center))
        return centroids
    
    def get_bottom_center_trajectory(self) -> List[Tuple[float, float]]:
        """Get bottom center points of all detections (vehicle rear)"""
        bottom_centers = []
        for box in self.detections:
            x_center = (box[0] + box[2]) / 2
            y_bottom = box[3]
            bottom_centers.append((x_center, y_bottom))
        return bottom_centers
    
    def predict_next_position(self) -> Optional[np.ndarray]:
        """Predict next position using linear extrapolation"""
        if len(self.detections) < 2:
            return self.get_latest_detection()
        
        prev_box = self.detections[-2]
        curr_box = self.detections[-1]
        
        # Simple linear prediction
        velocity = curr_box - prev_box
        predicted_box = curr_box + velocity
        
        return predicted_box
    
    def to_dict(self) -> Dict:
        """Convert track to dictionary"""
        return {
            'track_id': self.track_id,
            'is_confirmed': self.is_confirmed,
            'length': len(self.detections),
            'latest_detection': self.get_latest_detection().tolist() if self.get_latest_detection() is not None else None,
            'centroid_trajectory': self.get_centroid_trajectory(),
            'bottom_center_trajectory': self.get_bottom_center_trajectory(),
        }


class ByteTracker:
    """Multi-object tracking using ByteTrack algorithm"""
    
    def __init__(self, track_buffer: int = TRACK_BUFFER, high_threshold: float = HIGH_THRESHOLD, 
                 low_threshold: float = LOW_THRESHOLD):
        """
        Initialize tracker
        
        Args:
            track_buffer: Maximum frames to keep track without detection
            high_threshold: High confidence threshold
            low_threshold: Low confidence threshold
        """
        self.track_buffer = track_buffer
        self.high_threshold = high_threshold
        self.low_threshold = low_threshold
        
        self.tracks: Dict[int, Track] = {}  # Active tracks
        self.next_track_id = 1
        self.frame_idx = 0
    
    def update(self, detections: List, frame_idx: Optional[int] = None) -> Dict[int, Track]:
        """
        Update tracks with new detections
        
        Args:
            detections: List of Detection objects from detector
            frame_idx: Current frame index
        
        Returns:
            Dictionary of active tracks {track_id: Track}
        """
        if frame_idx is not None:
            self.frame_idx = frame_idx
        else:
            self.frame_idx += 1
        
        # Extract detection boxes and confidences
        detection_boxes = []
        confidences = []
        
        for det in detections:
            detection_boxes.append(det.box)
            confidences.append(det.confidence)
        
        detection_boxes = np.array(detection_boxes) if detection_boxes else np.zeros((0, 4))
        confidences = np.array(confidences) if confidences else np.array([])
        
        # Separate high and low confidence detections
        if len(confidences) > 0:
            high_conf_mask = confidences > self.high_threshold
            high_conf_boxes = detection_boxes[high_conf_mask]
            low_conf_boxes = detection_boxes[~high_conf_mask]
        else:
            high_conf_boxes = np.zeros((0, 4))
            low_conf_boxes = np.zeros((0, 4))
        
        # Match high confidence detections to existing tracks
        matched_track_ids = set()
        for track_id, track in list(self.tracks.items()):
            if len(high_conf_boxes) > 0:
                # Find closest detection
                latest_det = track.get_latest_detection()
                if latest_det is not None:
                    distances = self._compute_iou_distances(latest_det.reshape(1, 4), high_conf_boxes)
                    closest_idx = np.argmin(distances)
                    
                    if distances[closest_idx] < 0.3:  # IoU threshold
                        track.add_detection(high_conf_boxes[closest_idx], self.frame_idx)
                        matched_track_ids.add(track_id)
        
        # Create new tracks for unmatched detections
        for i, box in enumerate(high_conf_boxes):
            # Check if this detection is already matched
            already_matched = False
            for track_id in matched_track_ids:
                if np.array_equal(box, self.tracks[track_id].get_latest_detection()):
                    already_matched = True
                    break
            
            if not already_matched:
                new_track = Track(self.next_track_id)
                new_track.add_detection(box, self.frame_idx)
                self.tracks[self.next_track_id] = new_track
                self.next_track_id += 1
        
        # Update unmatched tracks
        for track_id, track in list(self.tracks.items()):
            track.time_since_update += 1
            
            # Remove lost tracks
            if track.time_since_update > self.track_buffer:
                del self.tracks[track_id]
        
        return self.tracks.copy()
    
    def _compute_iou_distances(self, boxes1: np.ndarray, boxes2: np.ndarray) -> np.ndarray:
        """
        Compute IoU-based distances between boxes
        
        Args:
            boxes1: Array of boxes shape (N, 4) [x1, y1, x2, y2]
            boxes2: Array of boxes shape (M, 4) [x1, y1, x2, y2]
        
        Returns:
            Distance matrix shape (N, M), where distance = 1 - IoU
        """
        N, M = len(boxes1), len(boxes2)
        distances = np.zeros((N, M))
        
        for i in range(N):
            for j in range(M):
                iou = self._compute_iou(boxes1[i], boxes2[j])
                distances[i, j] = 1 - iou
        
        return distances
    
    def _compute_iou(self, box1: np.ndarray, box2: np.ndarray) -> float:
        """
        Compute Intersection over Union (IoU)
        
        Args:
            box1: Box [x1, y1, x2, y2]
            box2: Box [x1, y1, x2, y2]
        
        Returns:
            IoU value [0, 1]
        """
        x1_inter = max(box1[0], box2[0])
        y1_inter = max(box1[1], box2[1])
        x2_inter = min(box1[2], box2[2])
        y2_inter = min(box1[3], box2[3])
        
        if x2_inter < x1_inter or y2_inter < y1_inter:
            return 0.0
        
        inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)
        
        box1_area = (box1[2] - box1[0]) * (box1[3] - box1[1])
        box2_area = (box2[2] - box2[0]) * (box2[3] - box2[1])
        
        union_area = box1_area + box2_area - inter_area
        
        if union_area == 0:
            return 0.0
        
        return inter_area / union_area
    
    def get_tracks(self) -> Dict[int, Track]:
        """Get all active tracks"""
        return self.tracks.copy()
    
    def get_confirmed_tracks(self) -> Dict[int, Track]:
        """Get only confirmed tracks"""
        return {tid: track for tid, track in self.tracks.items() if track.is_confirmed}
    
    def reset(self) -> None:
        """Reset tracker state"""
        self.tracks.clear()
        self.next_track_id = 1
        self.frame_idx = 0
        logger.info("Tracker reset")
