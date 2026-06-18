"""
Optimal frame selection module
Selects the best frame from a track for downstream analysis
"""

import cv2
import numpy as np
from typing import Optional, List, Dict, Tuple
from src.utils.logger import get_logger
from src.utils.constants import (
    BLUR_THRESHOLD,
    COMPLETENESS_THRESHOLD,
    OCCLUSION_THRESHOLD,
    OPTIMAL_FRAME_WEIGHTS,
)

logger = get_logger(__name__)


class OptimalFrameSelector:
    """Select optimal frame from vehicle track for further analysis"""
    
    @staticmethod
    def detect_blur(image: np.ndarray, threshold: float = BLUR_THRESHOLD) -> Tuple[float, bool]:
        """
        Detect image blur using Laplacian variance
        
        Args:
            image: Input image (BGR)
            threshold: Blur threshold
        
        Returns:
            Tuple (blur_score, is_blurry)
        """
        if image is None or image.size == 0:
            return 0.0, True
        
        try:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            laplacian_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            
            # Normalize score to [0, 1]
            blur_score = min(laplacian_var / max(threshold, 1), 1.0)
            is_blurry = laplacian_var < threshold
            
            return blur_score, is_blurry
        
        except Exception as e:
            logger.warning(f"Error detecting blur: {str(e)}")
            return 0.0, True
    
    @staticmethod
    def detect_vehicle_completeness(
        image: np.ndarray,
        bbox: Optional[np.ndarray] = None,
        threshold: float = COMPLETENESS_THRESHOLD
    ) -> Tuple[float, bool]:
        """
        Detect if vehicle is complete and not truncated
        
        Args:
            image: Input image
            bbox: Bounding box [x1, y1, x2, y2] (optional)
            threshold: Completeness threshold
        
        Returns:
            Tuple (completeness_score, is_complete)
        """
        if image is None or image.size == 0:
            return 0.0, False
        
        try:
            h, w = image.shape[:2]
            
            # If bbox provided, check if it's within image bounds
            if bbox is not None:
                x1, y1, x2, y2 = bbox
                
                # Check margins (ensure vehicle is not too close to edges)
                margin_left = (x1 - 0) / w if x1 > 0 else 0
                margin_right = (w - x2) / w if x2 < w else 0
                margin_top = (y1 - 0) / h if y1 > 0 else 0
                margin_bottom = (h - y2) / h if y2 < h else 0
                
                completeness_score = (margin_left + margin_right + margin_top + margin_bottom) / 4
            else:
                # Default completeness score
                completeness_score = 0.5
            
            is_complete = completeness_score >= threshold
            return completeness_score, is_complete
        
        except Exception as e:
            logger.warning(f"Error detecting completeness: {str(e)}")
            return 0.0, False
    
    @staticmethod
    def detect_occlusion(
        image: np.ndarray,
        threshold: float = OCCLUSION_THRESHOLD
    ) -> Tuple[float, bool]:
        """
        Detect occlusion in image (simplified using edge density)
        
        Args:
            image: Input image
            threshold: Occlusion threshold (minimum unoccluded ratio)
        
        Returns:
            Tuple (occlusion_score, is_unoccluded)
        """
        if image is None or image.size == 0:
            return 0.0, False
        
        try:
            # Convert to grayscale
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
            
            # Use Canny edge detection
            edges = cv2.Canny(gray, 50, 150)
            
            # Calculate edge density
            total_pixels = edges.size
            edge_pixels = np.count_nonzero(edges)
            edge_density = edge_pixels / total_pixels if total_pixels > 0 else 0
            
            # High edge density suggests less occlusion
            occlusion_score = edge_density
            is_unoccluded = occlusion_score >= threshold
            
            return occlusion_score, is_unoccluded
        
        except Exception as e:
            logger.warning(f"Error detecting occlusion: {str(e)}")
            return 0.0, False
    
    @staticmethod
    def calculate_frame_quality(
        image: np.ndarray,
        bbox: Optional[np.ndarray] = None,
        task_type: str = 'plate'
    ) -> float:
        """
        Calculate overall frame quality score
        
        Args:
            image: Input image
            bbox: Bounding box (optional)
            task_type: 'plate' or 'vehicle'
        
        Returns:
            Quality score [0, 1]
        """
        if image is None or image.size == 0:
            return 0.0
        
        try:
            # Get individual scores
            blur_score, _ = OptimalFrameSelector.detect_blur(image)
            completeness_score, _ = OptimalFrameSelector.detect_vehicle_completeness(image, bbox)
            occlusion_score, _ = OptimalFrameSelector.detect_occlusion(image)
            
            # Get weights for task type
            weights = OPTIMAL_FRAME_WEIGHTS.get(task_type, {
                'clarity': 0.33,
                'completeness': 0.33,
                'occlusion': 0.34,
            })
            
            # Calculate weighted score
            total_score = (
                blur_score * weights['clarity'] +
                completeness_score * weights['completeness'] +
                occlusion_score * weights['occlusion']
            )
            
            return min(total_score, 1.0)
        
        except Exception as e:
            logger.warning(f"Error calculating frame quality: {str(e)}")
            return 0.0
    
    @staticmethod
    def select_optimal_frame(
        frames: List[np.ndarray],
        bboxes: Optional[List[np.ndarray]] = None,
        task_type: str = 'plate'
    ) -> Tuple[Optional[np.ndarray], int, float]:
        """
        Select optimal frame from list
        
        Args:
            frames: List of images
            bboxes: List of bounding boxes (optional)
            task_type: 'plate' or 'vehicle'
        
        Returns:
            Tuple (best_frame, best_index, best_score)
        """
        if not frames:
            return None, -1, 0.0
        
        best_score = -1
        best_index = -1
        best_frame = None
        
        for i, frame in enumerate(frames):
            bbox = bboxes[i] if bboxes and i < len(bboxes) else None
            quality_score = OptimalFrameSelector.calculate_frame_quality(
                frame,
                bbox,
                task_type
            )
            
            if quality_score > best_score:
                best_score = quality_score
                best_index = i
                best_frame = frame
        
        logger.debug(
            f"Selected frame {best_index} with quality score {best_score:.3f} for {task_type} task"
        )
        
        return best_frame, best_index, best_score
