"""
Configuration management
"""

import os
import json
from pathlib import Path
from typing import Any, Dict, Optional
import yaml
from dotenv import load_dotenv


class Config:
    """Configuration manager"""
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration
        
        Args:
            config_path: Path to configuration file (YAML/JSON)
        """
        # Load environment variables
        load_dotenv()
        
        # Default configuration
        self.config = self._get_default_config()
        
        # Load from file if provided
        if config_path and os.path.exists(config_path):
            self._load_from_file(config_path)
        
        # Override with environment variables
        self._load_from_env()
    
    def _get_default_config(self) -> Dict[str, Any]:
        """Get default configuration"""
        return {
            'video': {
                'input_format': 'mp4',
                'fps': 30,
                'target_resolution': [1920, 1080],
                'frame_skip': 1,
            },
            'detection': {
                'model': 'yolov11',
                'model_path': 'models/yolov11/best.pt',
                'confidence_threshold': 0.5,
                'nms_threshold': 0.45,
                'device': 'cuda',  # 'cuda' or 'cpu'
            },
            'tracking': {
                'tracker': 'bytetrack',
                'track_buffer': 30,
                'high_threshold': 0.1,
                'low_threshold': 0.5,
            },
            'traffic_counting': {
                'line_position': 360,
                'direction_labels': ['forward', 'backward'],
                'min_track_length': 5,  # Minimum track length to be considered valid
            },
            'plate_recognition': {
                'detector_model_path': 'models/plate_detector/best.pt',
                'ocr_engine': 'paddleocr',  # 'paddleocr' or 'easyocr'
                'confidence_threshold': 0.5,
            },
            'color_classification': {
                'model_type': 'hsv',  # 'hsv' or 'cnn'
                'confidence_threshold': 0.6,
            },
            'frame_selection': {
                'blur_threshold': 50.0,
                'completeness_threshold': 0.8,
                'occlusion_threshold': 0.7,
            },
            'database': {
                'engine': 'postgresql',  # 'postgresql', 'sqlite', 'mongodb'
                'host': 'localhost',
                'port': 5432,
                'user': 'traffic_user',
                'password': 'password',
                'database': 'traffic_db',
                'connection_timeout': 30,
                'pool_size': 10,
            },
            'api': {
                'host': '0.0.0.0',
                'port': 8000,
                'workers': 4,
                'debug': False,
                'max_upload_size': 5 * 1024 * 1024 * 1024,  # 5GB
            },
            'logging': {
                'level': 'INFO',
                'log_dir': 'logs',
                'file_size': 500 * 1024 * 1024,  # 500MB
                'retention_days': 10,
            },
            'cache': {
                'enabled': True,
                'expiration_time': 3600,  # 1 hour
                'max_size': 100,
            },
        }
    
    def _load_from_file(self, file_path: str) -> None:
        """
        Load configuration from YAML or JSON file
        
        Args:
            file_path: Path to configuration file
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Configuration file not found: {file_path}")
        
        try:
            if file_path.suffix.lower() in ['.yaml', '.yml']:
                with open(file_path, 'r', encoding='utf-8') as f:
                    loaded_config = yaml.safe_load(f)
            elif file_path.suffix.lower() == '.json':
                with open(file_path, 'r', encoding='utf-8') as f:
                    loaded_config = json.load(f)
            else:
                raise ValueError(f"Unsupported file format: {file_path.suffix}")
            
            # Merge with default config
            self._merge_config(self.config, loaded_config or {})
        
        except Exception as e:
            raise RuntimeError(f"Failed to load configuration from {file_path}: {str(e)}")
    
    def _load_from_env(self) -> None:
        """Override configuration with environment variables"""
        
        # Video settings
        if fps := os.getenv('VIDEO_FPS'):
            self.config['video']['fps'] = int(fps)
        
        # Detection settings
        if model_path := os.getenv('DETECTION_MODEL_PATH'):
            self.config['detection']['model_path'] = model_path
        
        if confidence := os.getenv('DETECTION_CONFIDENCE'):
            self.config['detection']['confidence_threshold'] = float(confidence)
        
        if device := os.getenv('DEVICE'):
            self.config['detection']['device'] = device
        
        # Database settings
        if db_url := os.getenv('DATABASE_URL'):
            self._parse_database_url(db_url)
        
        # API settings
        if api_port := os.getenv('API_PORT'):
            self.config['api']['port'] = int(api_port)
        
        # Logging settings
        if log_level := os.getenv('LOG_LEVEL'):
            self.config['logging']['level'] = log_level
    
    def _merge_config(self, base: Dict, override: Dict) -> None:
        """
        Recursively merge override config into base config
        
        Args:
            base: Base configuration dictionary
            override: Override configuration dictionary
        """
        for key, value in override.items():
            if key in base and isinstance(base[key], dict) and isinstance(value, dict):
                self._merge_config(base[key], value)
            else:
                base[key] = value
    
    def _parse_database_url(self, url: str) -> None:
        """
        Parse database URL and update configuration
        
        Args:
            url: Database connection URL
        """
        # Example: postgresql://user:password@localhost:5432/dbname
        import re
        pattern = r'(\w+)://(\w+):(\w+)@([\w.]+):(\d+)/(\w+)'
        match = re.match(pattern, url)
        
        if match:
            engine, user, password, host, port, database = match.groups()
            self.config['database'].update({
                'engine': engine,
                'user': user,
                'password': password,
                'host': host,
                'port': int(port),
                'database': database,
            })
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get configuration value by dot-notation key
        
        Args:
            key: Configuration key (e.g., 'detection.confidence_threshold')
            default: Default value if key not found
        
        Returns:
            Configuration value or default
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict):
                value = value.get(k)
                if value is None:
                    return default
            else:
                return default
        
        return value
    
    def set(self, key: str, value: Any) -> None:
        """
        Set configuration value by dot-notation key
        
        Args:
            key: Configuration key (e.g., 'detection.confidence_threshold')
            value: Value to set
        """
        keys = key.split('.')
        config = self.config
        
        for k in keys[:-1]:
            if k not in config:
                config[k] = {}
            config = config[k]
        
        config[keys[-1]] = value
    
    def to_dict(self) -> Dict[str, Any]:
        """Get all configuration as dictionary"""
        return self.config.copy()
    
    def to_yaml(self) -> str:
        """Get configuration as YAML string"""
        return yaml.dump(self.config, default_flow_style=False)
    
    def to_json(self) -> str:
        """Get configuration as JSON string"""
        return json.dumps(self.config, indent=2)


# Global configuration instance
_config_instance: Optional[Config] = None


def get_config(config_path: Optional[str] = None) -> Config:
    """
    Get or create global configuration instance
    
    Args:
        config_path: Path to configuration file
    
    Returns:
        Configuration instance
    """
    global _config_instance
    if _config_instance is None:
        _config_instance = Config(config_path)
    return _config_instance
