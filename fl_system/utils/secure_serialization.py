"""Secure serialization utilities for model weights and parameters."""
import pickle
import hmac
import hashlib
import json
import numpy as np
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
        
        # Calculate HMAC
        hmac_obj = hmac.new(self.secret_key, json_data.encode(), hashlib.sha256)
        signature = hmac_obj.digest()
        
        return json_data.encode(), signature
    
    def deserialize(self, data: bytes, signature: bytes) -> Any:
        """Deserialize data after verifying HMAC."""
        # Verify HMAC
        hmac_obj = hmac.new(self.secret_key, data, hashlib.sha256)
        if not hmac.compare_digest(hmac_obj.digest(), signature):
            raise ValueError("Invalid HMAC signature - data may be tampered")
        
        # JSON deserialize
        json_data = json.loads(data.decode())
        
        # Convert back to numpy arrays
        return self._deserialize_numpy(json_data)
    
    def serialize_model_weights(self, weights: List[np.ndarray]) -> Tuple[bytes, bytes]:
        """Specifically handle model weight serialization."""
        return self.serialize(weights)
    
    def deserialize_model_weights(self, data: bytes, signature: bytes) -> List[np.ndarray]:
        """Specifically handle model weight deserialization."""
        weights = self.deserialize(data, signature)
        if not isinstance(weights, list):
            raise ValueError("Deserialized data is not a list of weights")
        return weights