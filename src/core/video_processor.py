"""
Video processing module
Handles video reading and frame processing
"""

import cv2
import numpy as np
from typing import Optional, Tuple, Iterator, List
from pathlib import Path

from src.utils.logger import get_logger
from src.utils.constants import DEFAULT_IMAGE_WIDTH, DEFAULT_IMAGE_HEIGHT

logger = get_logger(__name__)


class VideoReader:
    """Read video files and extract frames"""
    
    def __init__(self, video_path: str, target_fps: Optional[int] = None):
        """
        Initialize video reader
        
        Args:
            video_path: Path to video file
            target_fps: Target FPS for frame extraction (None = use video FPS)
        """
        self.video_path = Path(video_path)
        self.target_fps = target_fps
        
        # Validate video file
        if not self.video_path.exists():
            raise FileNotFoundError(f"Video file not found: {video_path}")
        
        # Open video
        self.cap = cv2.VideoCapture(str(self.video_path))
        
        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video: {video_path}")
        
        # Get video properties
        self.fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        self.duration = self.total_frames / self.fps if self.fps > 0 else 0
        
        # Calculate frame skip
        if target_fps and self.fps > target_fps:
            self.frame_skip = int(self.fps / target_fps)
        else:
            self.frame_skip = 1
        
        logger.info(
            f"Video opened: {video_path}\n"
            f"Resolution: {self.width}x{self.height}\n"
            f"FPS: {self.fps}, Total frames: {self.total_frames}, Duration: {self.duration:.1f}s"
        )
    
    def __iter__(self) -> Iterator[Tuple[np.ndarray, int]]:
        """Iterate through frames"""
        frame_idx = 0
        frame_count = 0
        
        while True:
            ret, frame = self.cap.read()
            
            if not ret:
                break
            
            # Skip frames according to frame_skip
            if frame_idx % self.frame_skip == 0:
                yield frame, frame_idx
                frame_count += 1
            
            frame_idx += 1
        
        logger.info(f"Finished reading video, extracted {frame_count} frames")
    
    def get_frame(self, frame_idx: int) -> Optional[np.ndarray]:
        """
        Get specific frame by index
        
        Args:
            frame_idx: Frame index
        
        Returns:
            Frame or None if failed
        """
        try:
            self.cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = self.cap.read()
            return frame if ret else None
        except Exception as e:
            logger.warning(f"Failed to get frame {frame_idx}: {str(e)}")
            return None
    
    def get_frames_range(self, start_idx: int, end_idx: int) -> List[np.ndarray]:
        """
        Get frames in range
        
        Args:
            start_idx: Start frame index (inclusive)
            end_idx: End frame index (exclusive)
        
        Returns:
            List of frames
        """
        frames = []
        for i in range(start_idx, end_idx):
            frame = self.get_frame(i)
            if frame is not None:
                frames.append(frame)
        return frames
    
    def close(self) -> None:
        """Close video reader"""
        if self.cap:
            self.cap.release()
            logger.info("Video reader closed")
    
    def __del__(self):
        self.close()


class VideoProcessor:
    """Process video frames with detection and tracking"""
    
    def __init__(
        self,
        detector,
        tracker,
        traffic_counter,
        target_resolution: Optional[Tuple[int, int]] = None,
        target_fps: Optional[int] = None
    ):
        """
        Initialize video processor
        
        Args:
            detector: VehicleDetector instance
            tracker: ByteTracker instance
            traffic_counter: TrafficCounter instance
            target_resolution: Target resolution (width, height)
            target_fps: Target FPS for processing
        """
        self.detector = detector
        self.tracker = tracker
        self.traffic_counter = traffic_counter
        self.target_resolution = target_resolution
        self.target_fps = target_fps
    
    def process_frame(self, frame: np.ndarray, frame_idx: int) -> Tuple[np.ndarray, dict]:
        """
        Process single frame
        
        Args:
            frame: Input frame
            frame_idx: Frame index
        
        Returns:
            Tuple (annotated_frame, results)
        """
        # Resize frame if needed
        if self.target_resolution:
            frame = cv2.resize(frame, self.target_resolution)
        
        # Detect vehicles
        detections = self.detector.detect(frame)
        
        # Update tracks
        tracks = self.tracker.update(detections, frame_idx)
        
        # Update traffic count
        counting_result = self.traffic_counter.update(tracks)
        
        # Annotate frame
        annotated_frame = self._annotate_frame(frame, detections, tracks)
        
        return annotated_frame, {
            'frame_idx': frame_idx,
            'detections': len(detections),
            'tracks': len(tracks),
            'counting_result': counting_result,
        }
    
    def _annotate_frame(
        self,
        frame: np.ndarray,
        detections: List,
        tracks: dict
    ) -> np.ndarray:
        """
        Annotate frame with detections and tracks
        
        Args:
            frame: Input frame
            detections: List of detections
            tracks: Dictionary of tracks
        
        Returns:
            Annotated frame
        """
        annotated = frame.copy()
        
        # Draw detections
        for detection in detections:
            x1, y1, x2, y2 = detection.box.astype(int)
            cv2.rectangle(annotated, (x1, y1), (x2, y2), (0, 255, 0), 2)
            
            # Draw class label
            label = f"{detection.class_name} {detection.confidence:.2f}"
            cv2.putText(
                annotated,
                label,
                (x1, y1 - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.5,
                (0, 255, 0),
                2
            )
        
        # Draw tracks
        for track_id, track in tracks.items():
            trajectory = track.get_centroid_trajectory()
            
            if len(trajectory) > 1:
                # Draw trajectory
                points = np.array(trajectory).astype(np.int32)
                cv2.polylines(annotated, [points], False, (255, 0, 0), 2)
                
                # Draw track ID
                if trajectory:
                    cv2.putText(
                        annotated,
                        f"ID:{track_id}",
                        tuple(map(int, trajectory[-1])),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.5,
                        (255, 0, 0),
                        2
                    )
        
        # Draw counting line
        h, w = annotated.shape[:2]
        if self.traffic_counter.line_direction == 'horizontal':
            line_y = int(self.traffic_counter.line_position)
            cv2.line(annotated, (0, line_y), (w, line_y), (0, 0, 255), 3)
        else:  # vertical
            line_x = int(self.traffic_counter.line_position)
            cv2.line(annotated, (line_x, 0), (line_x, h), (0, 0, 255), 3)
        
        # Draw statistics
        stats_text = f"Forward: {self.traffic_counter.forward_count} | Backward: {self.traffic_counter.backward_count}"
        cv2.putText(
            annotated,
            stats_text,
            (10, 30),
            cv2.FONT_HERSHEY_SIMPLEX,
            1,
            (0, 255, 255),
            2
        )
        
        return annotated
