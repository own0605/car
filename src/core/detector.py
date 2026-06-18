"""
Object Detection Module using YOLOv11
"""

import cv2
import numpy as np
from typing import List, Tuple, Dict, Optional
from pathlib import Path
import torch
from ultralytics import YOLO

from src.utils.logger import get_logger
from src.utils.constants import DETECTION_CONFIDENCE_THRESHOLD, NMS_THRESHOLD

logger = get_logger(__name__)


class Detection:
    """Single detection result"""
    def __init__(self, box: np.ndarray, confidence: float, class_id: int, class_name: str):
        """
        Args:
            box: Detection box [x1, y1, x2, y2]
            confidence: Confidence score [0-1]
            class_id: Class ID
            class_name: Class name
        """
        self.box = box
        self.confidence = confidence
        self.class_id = class_id
        self.class_name = class_name
    
    @property
    def x1(self) -> float:
        return self.box[0]
    
    @property
    def y1(self) -> float:
        return self.box[1]
    
    @property
    def x2(self) -> float:
        return self.box[2]
    
    @property
    def y2(self) -> float:
        return self.box[3]
    
    @property
    def width(self) -> float:
        return self.x2 - self.x1
    
    @property
    def height(self) -> float:
        return self.y2 - self.y1
    
    @property
    def center(self) -> Tuple[float, float]:
        """Get center point of detection box"""
        return ((self.x1 + self.x2) / 2, (self.y1 + self.y2) / 2)
    
    @property
    def bottom_center(self) -> Tuple[float, float]:
        """Get bottom center point of detection box (vehicle rear)"""
        return ((self.x1 + self.x2) / 2, self.y2)
    
    def to_dict(self) -> Dict:
        """Convert to dictionary"""
        return {
            'box': self.box.tolist(),
            'confidence': float(self.confidence),
            'class_id': int(self.class_id),
            'class_name': self.class_name,
            'center': self.center,
            'bottom_center': self.bottom_center,
        }


class VehicleDetector:
    """Vehicle detection using YOLOv11"""
    
    def __init__(self, model_path: str, device: str = 'cuda', conf_threshold: float = None):
        """
        Initialize detector
        
        Args:
            model_path: Path to YOLOv11 model
            device: 'cuda' or 'cpu'
            conf_threshold: Confidence threshold
        """
        self.model_path = Path(model_path)
        self.device = device if torch.cuda.is_available() else 'cpu'
        self.conf_threshold = conf_threshold or DETECTION_CONFIDENCE_THRESHOLD
        self.nms_threshold = NMS_THRESHOLD
        
        # Load model
        self.model = YOLO(str(self.model_path))
        self.model.to(self.device)
        
        logger.info(f"Loaded YOLOv11 model from {self.model_path}")
        logger.info(f"Using device: {self.device}")
    
    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        Detect vehicles in frame
        
        Args:
            frame: Input frame (BGR format)
        
        Returns:
            List of Detection objects
        """
        if frame is None or frame.size == 0:
            return []
        
        try:
            # Run inference
            results = self.model(
                frame,
                conf=self.conf_threshold,
                iou=self.nms_threshold,
                verbose=False
            )
            
            detections = []
            
            if results and len(results) > 0:
                result = results[0]
                
                if result.boxes is not None:
                    boxes = result.boxes.xyxy.cpu().numpy()  # [x1, y1, x2, y2]
                    confidences = result.boxes.conf.cpu().numpy()
                    class_ids = result.boxes.cls.cpu().numpy().astype(int)
                    
                    for box, conf, class_id in zip(boxes, confidences, class_ids):
                        class_name = self.model.names.get(class_id, f'class_{class_id}')
                        detection = Detection(box, conf, class_id, class_name)
                        detections.append(detection)
            
            return detections
        
        except Exception as e:
            logger.error(f"Error during detection: {str(e)}")
            return []
    
    def detect_batch(self, frames: List[np.ndarray]) -> List[List[Detection]]:
        """
        Detect vehicles in multiple frames
        
        Args:
            frames: List of input frames
        
        Returns:
            List of detection lists
        """
        return [self.detect(frame) for frame in frames]
    
    def warm_up(self, shape: Tuple[int, int, int, int] = (1, 3, 640, 640)) -> None:
        """
        Warm up model with dummy input
        
        Args:
            shape: Input shape (batch, channels, height, width)
        """
        try:
            dummy_input = torch.zeros(shape, dtype=torch.float32, device=self.device)
            with torch.no_grad():
                _ = self.model(dummy_input, verbose=False)
            logger.info("Model warmed up successfully")
        except Exception as e:
            logger.warning(f"Failed to warm up model: {str(e)}")
    
    @property
    def model_names(self) -> Dict[int, str]:
        """Get class names mapping"""
        return self.model.names
