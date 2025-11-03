"""FL System utilities."""
import os
import sys
import logging
import tensorflow as tf
import numpy as np
from datetime import datetime
import pickle
import hmac
import hashlib
import json
import base64
import secrets
import time
from typing import Any, Dict, List, Tuple, Union, Optional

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
        with open(metrics_file, 'w') as f:
            for key, value in self.metrics.items():
                f.write(f"{key}: {value}\n")
        
    def get_latest_metrics(self):
        """Get metrics from the latest round."""
        return self.metrics.get(self.current_round, {})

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

class ClientAuthenticator:
    """Handles secure client authentication and session management."""
    
    def __init__(self, secret_key: bytes):
        """Initialize with server's secret key."""
        self.secret_key = secret_key
        self.challenges = {}  # client_id -> (nonce, timestamp)
        self.sessions = {}    # client_id -> (session_key, expiry)
        self.SESSION_DURATION = 3600  # 1 hour
        
    def generate_challenge(self, client_id: str) -> bytes:
        """Generate a challenge for client authentication."""
        nonce = secrets.token_bytes(32)
        timestamp = int(time.time())
        self.challenges[client_id] = (nonce, timestamp)
        return nonce
        
    def verify_challenge_response(self, client_id: str, response: bytes) -> bool:
        """Verify client's response to challenge."""
        if client_id not in self.challenges:
            return False
            
        nonce, timestamp = self.challenges[client_id]
        # Check if challenge has expired (5 minute window)
        if time.time() - timestamp > 300:
            del self.challenges[client_id]
            return False
            
        # Verify HMAC
        expected = hmac.new(self.secret_key, nonce, hashlib.sha256).digest()
        result = hmac.compare_digest(response, expected)
        
        # Clean up
        del self.challenges[client_id]
        return result
        
    def create_session(self, client_id: str) -> bytes:
        """Create a new session for authenticated client."""
        session_key = secrets.token_bytes(32)
        expiry = time.time() + self.SESSION_DURATION
        self.sessions[client_id] = (session_key, expiry)
        return session_key

# Create module-level instances
secure_serialization = SecureSerializer(secret_key=b'default_key')
authentication = ClientAuthenticator(secret_key=b'default_key')