"""
Trajectory analysis and processing
"""

import numpy as np
from typing import List, Tuple, Optional, Dict
from src.utils.logger import get_logger

logger = get_logger(__name__)


class TrajectoryAnalyzer:
    """Analyze and process vehicle trajectories"""
    
    @staticmethod
    def get_line_crossing(
        prev_point: Tuple[float, float],
        curr_point: Tuple[float, float],
        line_position: float,
        line_direction: str = 'horizontal'
    ) -> Tuple[bool, Optional[float]]:
        """
        Check if trajectory crosses a line
        
        Args:
            prev_point: Previous point (x, y)
            curr_point: Current point (x, y)
            line_position: Line position (y for horizontal, x for vertical)
            line_direction: 'horizontal' or 'vertical'
        
        Returns:
            Tuple (crossed: bool, cross_position: float or None)
        """
        prev_x, prev_y = prev_point
        curr_x, curr_y = curr_point
        
        if line_direction == 'horizontal':
            # Check if crosses horizontal line (y = line_position)
            if (prev_y <= line_position <= curr_y) or (curr_y <= line_position <= prev_y):
                # Calculate crossing x position
                if prev_y != curr_y:
                    cross_x = prev_x + (curr_x - prev_x) * (line_position - prev_y) / (curr_y - prev_y)
                    return True, cross_x
            return False, None
        
        else:  # vertical
            # Check if crosses vertical line (x = line_position)
            if (prev_x <= line_position <= curr_x) or (curr_x <= line_position <= prev_x):
                # Calculate crossing y position
                if prev_x != curr_x:
                    cross_y = prev_y + (curr_y - prev_y) * (line_position - prev_x) / (curr_x - prev_x)
                    return True, cross_y
            return False, None
    
    @staticmethod
    def determine_direction(
        prev_point: Tuple[float, float],
        curr_point: Tuple[float, float],
        line_position: float,
        line_direction: str = 'horizontal'
    ) -> Optional[str]:
        """
        Determine movement direction relative to line crossing
        
        Args:
            prev_point: Previous point (x, y)
            curr_point: Current point (x, y)
            line_position: Line position
            line_direction: 'horizontal' or 'vertical'
        
        Returns:
            'forward', 'backward', or None
        """
        prev_x, prev_y = prev_point
        curr_x, curr_y = curr_point
        
        if line_direction == 'horizontal':
            # For horizontal line:
            # forward: from top to bottom (y from large to small)
            # backward: from bottom to top (y from small to large)
            if prev_y > line_position and curr_y <= line_position:
                return 'forward'
            elif prev_y <= line_position and curr_y > line_position:
                return 'backward'
        
        else:  # vertical
            # For vertical line:
            # forward: from left to right (x from small to large)
            # backward: from right to left (x from large to small)
            if prev_x < line_position and curr_x >= line_position:
                return 'forward'
            elif prev_x >= line_position and curr_x < line_position:
                return 'backward'
        
        return None
    
    @staticmethod
    def smooth_trajectory(
        trajectory: List[Tuple[float, float]],
        window_size: int = 5
    ) -> List[Tuple[float, float]]:
        """
        Smooth trajectory using moving average
        
        Args:
            trajectory: List of (x, y) points
            window_size: Moving average window size
        
        Returns:
            Smoothed trajectory
        """
        if len(trajectory) <= window_size:
            return trajectory
        
        smoothed = []
        half_window = window_size // 2
        
        for i in range(len(trajectory)):
            start = max(0, i - half_window)
            end = min(len(trajectory), i + half_window + 1)
            
            window = trajectory[start:end]
            avg_x = np.mean([p[0] for p in window])
            avg_y = np.mean([p[1] for p in window])
            
            smoothed.append((avg_x, avg_y))
        
        return smoothed
    
    @staticmethod
    def calculate_velocity(
        prev_point: Tuple[float, float],
        curr_point: Tuple[float, float],
        time_diff: float = 1.0
    ) -> float:
        """
        Calculate velocity between two points
        
        Args:
            prev_point: Previous point (x, y)
            curr_point: Current point (x, y)
            time_diff: Time difference (frames or seconds)
        
        Returns:
            Velocity (pixels per frame or m/s)
        """
        dx = curr_point[0] - prev_point[0]
        dy = curr_point[1] - prev_point[1]
        distance = np.sqrt(dx**2 + dy**2)
        velocity = distance / time_diff if time_diff > 0 else 0
        return velocity
    
    @staticmethod
    def calculate_average_velocity(
        trajectory: List[Tuple[float, float]],
        time_diff: float = 1.0
    ) -> float:
        """
        Calculate average velocity over trajectory
        
        Args:
            trajectory: List of (x, y) points
            time_diff: Time difference per frame
        
        Returns:
            Average velocity
        """
        if len(trajectory) < 2:
            return 0.0
        
        velocities = []
        for i in range(1, len(trajectory)):
            v = TrajectoryAnalyzer.calculate_velocity(
                trajectory[i-1],
                trajectory[i],
                time_diff
            )
            velocities.append(v)
        
        return np.mean(velocities) if velocities else 0.0
    
    @staticmethod
    def calculate_trajectory_length(trajectory: List[Tuple[float, float]]) -> float:
        """
        Calculate total trajectory length
        
        Args:
            trajectory: List of (x, y) points
        
        Returns:
            Total distance traveled
        """
        if len(trajectory) < 2:
            return 0.0
        
        total_length = 0.0
        for i in range(1, len(trajectory)):
            dx = trajectory[i][0] - trajectory[i-1][0]
            dy = trajectory[i][1] - trajectory[i-1][1]
            distance = np.sqrt(dx**2 + dy**2)
            total_length += distance
        
        return total_length
    
    @staticmethod
    def get_trajectory_direction(
        trajectory: List[Tuple[float, float]]
    ) -> Tuple[float, float]:
        """
        Get overall direction of trajectory
        
        Args:
            trajectory: List of (x, y) points
        
        Returns:
            Direction vector (normalized)
        """
        if len(trajectory) < 2:
            return (0, 0)
        
        start_point = trajectory[0]
        end_point = trajectory[-1]
        
        dx = end_point[0] - start_point[0]
        dy = end_point[1] - start_point[1]
        
        length = np.sqrt(dx**2 + dy**2)
        if length == 0:
            return (0, 0)
        
        return (dx / length, dy / length)
    
    @staticmethod
    def filter_short_trajectories(
        trajectories: Dict[int, List[Tuple[float, float]]],
        min_length: int = 5
    ) -> Dict[int, List[Tuple[float, float]]]:
        """
        Filter out short trajectories
        
        Args:
            trajectories: Dictionary of track_id -> trajectory
            min_length: Minimum trajectory length
        
        Returns:
            Filtered trajectories
        """
        return {
            track_id: traj
            for track_id, traj in trajectories.items()
            if len(traj) >= min_length
        }
