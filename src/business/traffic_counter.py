"""
Traffic flow counting module
Counts vehicles crossing a line in specific directions
"""

import numpy as np
from typing import Dict, List, Optional, Tuple
from collections import defaultdict
from datetime import datetime

from src.utils.logger import get_logger
from src.utils.constants import Direction
from src.core.trajectory import TrajectoryAnalyzer
from src.core.tracker import Track

logger = get_logger(__name__)


class TrafficCounter:
    """Count vehicle traffic flow"""
    
    def __init__(
        self,
        line_position: float,
        line_direction: str = 'horizontal',
        min_track_length: int = 5
    ):
        """
        Initialize traffic counter
        
        Args:
            line_position: Position of counting line (y for horizontal, x for vertical)
            line_direction: 'horizontal' or 'vertical'
            min_track_length: Minimum track length to be counted
        """
        self.line_position = line_position
        self.line_direction = line_direction
        self.min_track_length = min_track_length
        
        # Statistics
        self.forward_count = 0
        self.backward_count = 0
        self.vehicles_crossed = {}  # {track_id: {info}}
        self.tracks_processed = set()  # Track IDs already processed
    
    def update(self, tracks: Dict[int, Track]) -> Dict:
        """
        Update traffic count with new tracks
        
        Args:
            tracks: Dictionary of Track objects {track_id: Track}
        
        Returns:
            Dictionary with counting results
        """
        new_crossings = []
        
        for track_id, track in tracks.items():
            # Skip if already processed
            if track_id in self.tracks_processed:
                continue
            
            # Skip if track is too short
            if len(track.get_trajectory()) < self.min_track_length:
                continue
            
            # Check if track crosses the line
            trajectory = track.get_bottom_center_trajectory()  # Use vehicle rear center
            
            if len(trajectory) >= 2:
                # Check for line crossing
                for i in range(1, len(trajectory)):
                    prev_point = trajectory[i-1]
                    curr_point = trajectory[i]
                    
                    crossed, cross_pos = TrajectoryAnalyzer.get_line_crossing(
                        prev_point,
                        curr_point,
                        self.line_position,
                        self.line_direction
                    )
                    
                    if crossed:
                        # Determine direction
                        direction = TrajectoryAnalyzer.determine_direction(
                            prev_point,
                            curr_point,
                            self.line_position,
                            self.line_direction
                        )
                        
                        if direction == 'forward':
                            self.forward_count += 1
                            direction_label = Direction.FORWARD.value
                        elif direction == 'backward':
                            self.backward_count += 1
                            direction_label = Direction.BACKWARD.value
                        else:
                            continue
                        
                        # Record vehicle info
                        crossing_info = {
                            'track_id': track_id,
                            'direction': direction_label,
                            'cross_position': cross_pos,
                            'frame_index': i,
                            'timestamp': datetime.now().isoformat(),
                        }
                        
                        self.vehicles_crossed[track_id] = crossing_info
                        new_crossings.append(crossing_info)
                        
                        # Mark as processed
                        self.tracks_processed.add(track_id)
                        
                        logger.info(
                            f"Vehicle {track_id} crossed line - Direction: {direction_label}"
                        )
                        
                        break  # Count each track only once
        
        return {
            'forward_count': self.forward_count,
            'backward_count': self.backward_count,
            'total_count': self.forward_count + self.backward_count,
            'new_crossings': new_crossings,
        }
    
    def get_statistics(self) -> Dict:
        """
        Get traffic statistics
        
        Returns:
            Dictionary with traffic statistics
        """
        return {
            'forward_count': self.forward_count,
            'backward_count': self.backward_count,
            'total_count': self.forward_count + self.backward_count,
            'vehicles_crossed': self.vehicles_crossed,
        }
    
    def reset(self) -> None:
        """Reset counter"""
        self.forward_count = 0
        self.backward_count = 0
        self.vehicles_crossed.clear()
        self.tracks_processed.clear()
        logger.info("Traffic counter reset")
