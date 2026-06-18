"""
Attribute extraction module
Extracts vehicle attributes (plate, color, etc.) from optimal frames
"""

import cv2
import numpy as np
from typing import Dict, Optional, List
from src.utils.logger import get_logger

logger = get_logger(__name__)


class AttributeExtractor:
    """Extract vehicle attributes from frames"""
    
    def __init__(self):
        """Initialize attribute extractor"""
        pass
    
    def extract_roi(
        self,
        image: np.ndarray,
        bbox: np.ndarray,
        expand_ratio: float = 0.1
    ) -> np.ndarray:
        """
        Extract region of interest (ROI) from image
        
        Args:
            image: Input image
            bbox: Bounding box [x1, y1, x2, y2]
            expand_ratio: Ratio to expand ROI
        
        Returns:
            Cropped image
        """
        if image is None or image.size == 0:
            return None
        
        x1, y1, x2, y2 = bbox.astype(int)
        h, w = image.shape[:2]
        
        # Expand ROI
        width = x2 - x1
        height = y2 - y1
        expand_x = int(width * expand_ratio)
        expand_y = int(height * expand_ratio)
        
        # Apply bounds
        x1 = max(0, x1 - expand_x)
        y1 = max(0, y1 - expand_y)
        x2 = min(w, x2 + expand_x)
        y2 = min(h, y2 + expand_y)
        
        roi = image[y1:y2, x1:x2]
        return roi
    
    def extract_vehicle_attributes(self, vehicle_roi: np.ndarray) -> Dict:
        """
        Extract vehicle type and color attributes
        
        Args:
            vehicle_roi: Vehicle region of interest
        
        Returns:
            Dictionary with vehicle attributes
        """
        if vehicle_roi is None or vehicle_roi.size == 0:
            return {}
        
        try:
            # Extract color histogram
            hsv = cv2.cvtColor(vehicle_roi, cv2.COLOR_BGR2HSV)
            
            # Get dominant color
            h_hist = cv2.calcHist([hsv], [0], None, [256], [0, 256])
            dominant_hue = np.argmax(h_hist)
            
            # Determine vehicle color
            vehicle_color = self._classify_vehicle_color(dominant_hue)
            
            return {
                'vehicle_color': vehicle_color,
                'dominant_hue': int(dominant_hue),
            }
        
        except Exception as e:
            logger.warning(f"Error extracting vehicle attributes: {str(e)}")
            return {}
    
    def _classify_vehicle_color(self, hue: int) -> str:
        """
        Classify vehicle color based on HSV hue
        
        Args:
            hue: Hue value [0-180] in OpenCV
        
        Returns:
            Color name
        """
        if hue < 10 or hue > 170:
            return 'red'
        elif 10 <= hue < 25:
            return 'orange'
        elif 25 <= hue < 35:
            return 'yellow'
        elif 35 <= hue < 77:
            return 'green'
        elif 77 <= hue < 100:
            return 'cyan'
        elif 100 <= hue < 130:
            return 'blue'
        elif 130 <= hue < 170:
            return 'purple'
        else:
            return 'unknown'
