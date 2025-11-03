import os
import logging
import tensorflow as tf
import numpy as np
from datetime import datetime
import pickle
import hmac
import hashlib
import json
import base64
from typing import Any, Dict, List, Tuple, Union

class SecureSerializer:
    """Handles secure serialization and deserialization of model data."""
    
    def __init__(self, secret_key: bytes):
        """Initialize with a secret key for HMAC."""
        self.secret_key = secret_key
    
    def _serialize_numpy(self, obj: Any) -> Dict:
        """Serialize numpy arrays in a JSON-safe way."""
        if isinstance(obj, np.ndarray):
            return {
                '_type': 'ndarray',
                'data': base64.b64encode(obj.tobytes()).decode('utf-8'),
                'dtype': str(obj.dtype),
                'shape': obj.shape
            }
        elif isinstance(obj, (list, tuple)):
            return [self._serialize_numpy(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: self._serialize_numpy(v) for k, v in obj.items()}
        return obj
    
    def _deserialize_numpy(self, obj: Any) -> Any:
        """Deserialize numpy arrays from JSON-safe format."""
        if isinstance(obj, dict) and obj.get('_type') == 'ndarray':
            data = base64.b64decode(obj['data'].encode('utf-8'))
            return np.frombuffer(data, dtype=obj['dtype']).reshape(obj['shape'])
        elif isinstance(obj, list):
            return [self._deserialize_numpy(item) for item in obj]
        elif isinstance(obj, dict):
            return {k: self._deserialize_numpy(v) for k, v in obj.items()}
        return obj
    
    def serialize(self, data: Any) -> Tuple[bytes, bytes]:
        """Securely serialize data with HMAC."""
        # Convert numpy arrays to JSON-serializable format
        serializable_data = self._serialize_numpy(data)
        
        # JSON serialize
        json_data = json.dumps(serializable_data, sort_keys=True)
        
        # Create HMAC
        hmac_obj = hmac.new(self.secret_key, json_data.encode(), hashlib.sha256)
        signature = hmac_obj.digest()
        
        return json_data.encode(), signature

def setup_tensorflow():
    """Configure TensorFlow to suppress unnecessary warnings and optimize performance."""
    # Suppress TensorFlow logging except for errors
    os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
    
    # Disable OneDNN optimization messages
    os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
    
    # Enable memory growth to avoid taking all GPU memory
    try:
        gpus = tf.config.list_physical_devices('GPU')
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
    except:
        pass

def setup_logging(name, log_file=None):
    """Set up logging configuration."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # Create file handler if log_file is specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger

def get_timestamp():
    """Get current timestamp string."""
    return datetime.now().strftime("%Y%m%d_%H%M%S")

def create_experiment_dir(base_dir="experiments"):
    """Create a timestamped experiment directory."""
    timestamp = get_timestamp()
    exp_dir = os.path.join(base_dir, f"experiment_{timestamp}")
    os.makedirs(exp_dir, exist_ok=True)
    return exp_dir

def save_dict_to_file(dict_obj, filepath):
    """Save dictionary to a file."""
    with open(filepath, 'w') as f:
        for key, value in dict_obj.items():
            f.write(f"{key}: {value}\n")

class ExperimentTracker:
    """Track experiment metrics and progress."""
    
    def __init__(self, exp_dir):
        self.exp_dir = exp_dir
        self.metrics = {}
        self.current_round = 0
        
    def update_metrics(self, round_num, metrics):
        """Update metrics for current round."""
        self.metrics[round_num] = metrics
        self.current_round = round_num
        
    def save_metrics(self):
        """Save metrics to file."""
        metrics_file = os.path.join(self.exp_dir, "metrics.txt")
        save_dict_to_file(self.metrics, metrics_file)
        
    def get_latest_metrics(self):
        """Get metrics from the latest round."""
        return self.metrics.get(self.current_round, {})
        
    def has_improved(self, metric_name, patience=3):
        """Check if metric has improved in the last N rounds."""
        if len(self.metrics) < patience + 1:
            return True
            
        recent_values = [
            self.metrics[r].get(metric_name)
            for r in range(self.current_round - patience, self.current_round + 1)
            if r in self.metrics
        ]
        
        if not recent_values or None in recent_values:
            return True
            
        return recent_values[-1] > max(recent_values[:-1])

class Timer:
    """Simple timer for tracking execution time."""
    
    def __init__(self):
        self.start_time = None
        self.end_time = None
        
    def start(self):
        """Start the timer."""
        self.start_time = datetime.now()
        
    def stop(self):
        """Stop the timer."""
        self.end_time = datetime.now()
        
    def get_elapsed_time(self):
        """Get elapsed time in seconds."""
        if not self.start_time:
            return 0
        end = self.end_time or datetime.now()
        return (end - self.start_time).total_seconds()
        
    def reset(self):
        """Reset the timer."""
        self.start_time = None
        self.end_time = None

def setup_logging(name, log_file=None):
    """Set up logging configuration for server/client."""
    logger = logging.getLogger(name)
    logger.setLevel(logging.INFO)
    
    # Create formatter
    formatter = logging.Formatter(
        '%(asctime)s - %(name)s - %(levelname)s - %(message)s'
    )
    
    # Create console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # Create file handler if log_file is specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
    
    return logger