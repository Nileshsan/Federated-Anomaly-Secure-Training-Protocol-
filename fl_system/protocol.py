import enum
import json
import time
import socket
import logging
import hashlib
import threading
from typing import Tuple, Optional, Dict, Any

class MessageType(enum.Enum):
    # Handshake messages
    HANDSHAKE_INIT = "HANDSHAKE_INIT"
    HANDSHAKE_RESPONSE = "HANDSHAKE_RESPONSE" 
    HANDSHAKE_COMPLETE = "HANDSHAKE_COMPLETE"
    
    # Registration messages  
    REGISTER = "register"
    REGISTER_RESPONSE = "register_response"
    
    # Model update messages
    MODEL_UPDATE = "model_update"
    MODEL_UPDATE_ACK = "model_update_ack"
    MODEL_UPDATE_PROCESSED = "model_update_processed"
    MODEL_CHUNK = "model_chunk"
    MODEL_CHUNK_ACK = "chunk_ack"
    
    # Training control messages
    MODEL_INIT = "model_init"
    MODEL_INIT_RESPONSE = "model_init_response"
    TRAINING_START = "training_start" 
    TRAINING_COMPLETE = "training_complete"
    GLOBAL_MODEL = "global_model"
    
    # Heartbeat messages
    HEARTBEAT = "heartbeat"
    HEARTBEAT_RESPONSE = "heartbeat_response"
    
    # Error and disconnect 
    ERROR = "error"
    DISCONNECT = "disconnect"

class ProtocolHandler:
    def __init__(self, model=None, mode="server", logger=None):
        self.model = model
        self.mode = mode
        self.logger = logger or logging.getLogger(__name__)
        self.message_lock = threading.Lock()
        self.clients = {}
        self._message_seq = 0  # Initialize sequence counter
        self._expected_seq = 0  # Initialize expected sequence counter for receiving
        self._encryption_initialized = False
        self._encryption_key = None
        self._key_version = 0  # Track key version for synchronization
        
    def _generate_encryption_key(self):
        """Generate a new encryption key with version tracking."""
        try:
            import secrets
            key = secrets.token_bytes(32)  # 256-bit key
            self._key_version += 1
            self._encryption_key = key
            self._encryption_initialized = True
            return key
        except Exception as e:
            self.logger.error(f"Error generating encryption key: {e}")
            return None
            
    def _load_encryption_key(self, key_data):
        """Load encryption key from data."""
        try:
            if isinstance(key_data, dict):
                self._encryption_key = key_data.get('key')
                self._key_version = key_data.get('version', 0)
                self._encryption_initialized = True
            else:
                self._encryption_key = key_data
                self._key_version += 1
                self._encryption_initialized = True
        except Exception as e:
            self.logger.error(f"Error loading encryption key: {e}")
            return False
        return True
        
    def verify_encryption(self) -> bool:
        """Verify that encryption is properly initialized and keys are synchronized."""
        try:
            with self.message_lock:
                # Check if encryption is initialized
                if not self._encryption_initialized:
                    self.logger.warning("Encryption not initialized")
                    return False
                
                # Verify client keys are properly set
                for client_id, client_data in self.clients.items():
                    if not client_data.get("encryption_key"):
                        self.logger.warning(f"Missing encryption key for client {client_id}")
                        return False
                        
                    if not client_data.get("session_key"):
                        self.logger.warning(f"Missing session key for client {client_id}")
                        return False
                        
                return True
                
        except Exception as e:
            self.logger.error(f"Error verifying encryption state: {str(e)}")
            return False
        
    def validate_socket(self, sock: socket.socket) -> bool:
        """Validate that a socket is still valid and connected."""
        try:
            # Try to get socket status
            return sock and sock.fileno() != -1 and sock.getpeername()
        except:
            return False
            
    def send_model_update(self, sock: socket.socket, weights, model_metrics=None, timeout: int = 180) -> bool:
        """Send model weights update to the server."""
        try:
            if not self.validate_socket(sock):
                raise ValueError("Invalid or closed socket")
            
            message = {
                "type": MessageType.MODEL_UPDATE.value,
                "payload": {
                    "weights": weights,
                    "metrics": model_metrics or {},
                    "timestamp": time.time(),
                    "sequence": self._message_seq
                }
            }
            self._message_seq += 1
            
            return self.send_message(sock, message, timeout)
            
        except Exception as e:
            self.logger.error(f"Error sending model update: {str(e)}")
            return False
        
    def decode_weights(self, encoded_weights):
        """Decode model weights from encoded format."""
        if not encoded_weights:
            return None
        try:
            import base64
            import pickle
            import zlib
            
            # Try to decompress if compressed
            try:
                decoded = base64.b64decode(encoded_weights)
                decompressed = zlib.decompress(decoded)
                weights = pickle.loads(decompressed)
            except:
                # If decompression fails, try without decompression
                decoded = base64.b64decode(encoded_weights)
                weights = pickle.loads(decoded)
            
            return weights
        except Exception as e:
            self.logger.error(f"Error decoding weights: {str(e)}")
            return None

    def send_message(self, sock: socket.socket, message: Dict[str, Any], timeout: int = 30) -> bool:
        """Send a message with proper framing and ensures required fields."""
        try:
            if not sock:
                raise ValueError("Socket cannot be None")
            
            if sock.fileno() == -1:
                raise ConnectionError("Socket is closed")
            
            # Validate socket before sending
            try:
                sock.getpeername()
            except Exception:
                raise ConnectionError("Socket connection lost")
            
            # Ensure message has all required fields
            msg_to_send = message.copy()  # Make a copy to avoid modifying original
            
            # Validate and ensure required fields
            if not isinstance(msg_to_send, dict):
                raise ValueError("Message must be a dictionary")
            
            if 'type' not in msg_to_send:
                raise ValueError("Message must contain 'type' field")
            
            if 'payload' not in msg_to_send:
                msg_to_send['payload'] = {}
                
            # Add timestamp if missing
            if 'timestamp' not in msg_to_send:
                msg_to_send['timestamp'] = time.time()
                
            # Add sequence if missing
            if 'sequence' not in msg_to_send:
                msg_to_send['sequence'] = getattr(self, '_message_seq', 0) + 1
                self._message_seq = msg_to_send['sequence']
            
            # Convert to bytes and get length
            message_bytes = json.dumps(msg_to_send).encode('utf-8')
            length = len(message_bytes)
            
            with self.message_lock:
                # Send length prefix
                sock.sendall(length.to_bytes(4, byteorder='big'))
                # Send message
                sock.sendall(message_bytes)
            return True
        except Exception as e:
            self.logger.error(f"Error sending message: {str(e)}")
            return False
            
    def receive_message(self, sock: socket.socket, timeout: int = 30) -> Tuple[bool, Optional[Dict[str, Any]]]:
        """Receive a message with proper framing and validation."""
        try:
            # Get message length
            length_bytes = sock.recv(4)
            if not length_bytes:
                return False, None
            length = int.from_bytes(length_bytes, byteorder='big')
            
            # Get full message
            message_bytes = b''
            while len(message_bytes) < length:
                chunk = sock.recv(min(4096, length - len(message_bytes)))
                if not chunk:
                    return False, None
                message_bytes += chunk
                
            message = json.loads(message_bytes.decode('utf-8'))
            
            # Validate message structure
            if not isinstance(message, dict):
                raise ValueError("Message must be a dictionary")
            
            # Only type and payload are strictly required
            required_fields = {'type', 'payload'}
            missing_fields = required_fields - set(message.keys())
            if missing_fields:
                raise ValueError(f"Message missing required fields: {missing_fields}")
            
            # Add timestamp if missing
            if 'timestamp' not in message:
                message['timestamp'] = time.time()
            else:
                # Validate timestamp if present
                msg_time = float(message['timestamp'])
                time_diff = abs(time.time() - msg_time)
                if time_diff > 300:  # 5 minutes
                    self.logger.warning(f"Message has suspicious timestamp (diff: {time_diff:.1f}s)")
            
            # Handle sequence if present
            if 'sequence' in message:
                seq = int(message['sequence'])
                exp_seq = getattr(self, '_expected_seq', 0)
                if seq != exp_seq:
                    self.logger.warning(f"Message sequence mismatch: expected {exp_seq}, got {seq}")
                self._expected_seq = seq + 1
            
            return True, message
        except Exception as e:
            self.logger.error(f"Error receiving message: {str(e)}")
            return False, None
            
    def perform_handshake_server(self, sock: socket.socket) -> Tuple[bool, Optional[str]]:
        """Perform server-side handshake."""
        try:
            # Generate/load encryption key
            if not self._encryption_key:
                key = self._generate_encryption_key()
                if not key:
                    self.logger.error("Failed to generate encryption key")
                    return False, None
                    
            # Send handshake init with encryption info
            init_msg = {
                'type': MessageType.HANDSHAKE_INIT.value,
                'timestamp': time.time(),
                'payload': {
                    'server_time': time.time(),
                    'version': '1.0',
                    'protocol_version': '1.0',
                    'encryption': {
                        'key': self._encryption_key,
                        'version': self._key_version,
                        'hash': hashlib.sha256(self._encryption_key).hexdigest()[:8]
                    }
                }
            }
            if not self.send_message(sock, init_msg):
                return False, None
                
            # Wait for response and verify key acceptance
            success, msg = self.receive_message(sock)
            if not success or msg.get('type') != MessageType.HANDSHAKE_RESPONSE.value:
                return False, None
                
            # Verify key synchronization
            response_payload = msg.get('payload', {})
            if response_payload.get('encryption', {}).get('hash') != init_msg['payload']['encryption']['hash']:
                self.logger.error("Key synchronization failed - hash mismatch")
                return False, None
                
            # Generate client ID and complete handshake
            client_id = f"client_{int(time.time() * 1000)}"
            
            # Send completion
            session_token = hashlib.sha256(str(time.time()).encode()).hexdigest()
            completion = {
                'type': MessageType.HANDSHAKE_COMPLETE.value,
                'timestamp': time.time(),
                'payload': {
                    'status': 'success',
                    'client_id': client_id,
                    'session_token': session_token
                }
            }
            if not self.send_message(sock, completion):
                return False, None
                
            # Mark encryption as initialized for this client
            with self.message_lock:
                self.clients[client_id] = {
                    'session_key': session_token,
                    'handshake_complete': True,
                    'encryption_initialized': True
                }
                self._encryption_initialized = True
                
            return True, client_id
        except Exception as e:
            self.logger.error(f"Handshake error: {str(e)}")
            return False, None
            
    def perform_handshake_client(self, sock: socket.socket) -> bool:
        """Perform client-side handshake."""
        try:
            # Wait for handshake init
            success, msg = self.receive_message(sock)
            if not success or msg.get('type') != MessageType.HANDSHAKE_INIT.value:
                raise Exception("Invalid handshake init: Connection closed")
                
            # Extract server info
            payload = msg.get('payload', {})
            if not payload.get('server_time') or not payload.get('protocol_version'):
                raise Exception("Missing required server info in handshake init")
                
            # Send handshake response
            response = {
                'type': MessageType.HANDSHAKE_RESPONSE.value,
                'timestamp': time.time(),
                'payload': {
                    'client_time': time.time(),
                    'version': '1.0',
                    'metadata': {
                        'mode': 'client',
                        'capabilities': ['python']
                    }
                }
            }
            if not self.send_message(sock, response):
                return False
                
            # Wait for handshake complete
            success, msg = self.receive_message(sock)
            if not success or msg.get('type') != MessageType.HANDSHAKE_COMPLETE.value:
                return False
                
            # Store session token if provided
            if msg.get('payload', {}).get('session_token'):
                self.session_token = msg['payload']['session_token']
                
            return True
        except Exception as e:
            self.logger.error(f"Handshake error: {str(e)}")
            return False

    def send_model_update(self, sock: socket.socket, round_num: int, weights, metrics: dict = None, timeout: int = 120) -> bool:
        """Send a model update to the server and wait for acknowledgment.

        This helper provides a simple, backwards-compatible helper so clients
        can submit a full model (serialized/base64) in one message. The server
        may respond with a 'model_update_ack' and later a 'model_update_processed'
        message. We wait for these (with a timeout) and return True if the
        server acknowledged the update or indicated processing.
        """
        try:
            if not sock:
                raise ValueError("Socket cannot be None")

            # Build the message payload
            payload = {
                'round': round_num,
                'weights': weights,
                'metrics': metrics or {}
            }

            msg = {
                'type': MessageType.MODEL_UPDATE.value,
                'timestamp': time.time(),
                'payload': payload
            }

            if not self.send_message(sock, msg):
                self.logger.error("Failed to send model_update message")
                return False

            # Wait for initial ack (non-blocking with timeout)
            success, ack = self.receive_message(sock, timeout=timeout)
            if not success or not ack:
                # Could be that server processes asynchronously; treat as failure
                self.logger.error("No acknowledgment received for model_update")
                return False

            ack_type = ack.get('type')
            if ack_type not in (MessageType.MODEL_UPDATE_ACK.value, 'model_update_ack'):
                # Server returned unexpected response but we will still consider this a failure
                self.logger.warning(f"Unexpected ack type for model_update: {ack_type}")

            # Try to read a processing confirmation message (optional)
            try:
                success2, processed = self.receive_message(sock, timeout=timeout)
                if success2 and processed and processed.get('type') in (MessageType.MODEL_UPDATE_PROCESSED.value, 'model_update_processed'):
                    self.logger.info("Model update processed by server")
                    return True
            except Exception:
                # If no processed message, that's acceptable — server may process asynchronously
                pass

            # If we received an ack at least, return True
            return True

        except Exception as e:
            self.logger.error(f"Error in send_model_update: {str(e)}")
            return False

    def decrypt_weights(self, encoded_weights):
        """Decode weights sent by client.

        This helper accepts either:
        - a base64-encoded string of pickled (and optionally compressed) bytes
        - raw bytes (pickled or JSON)
        - a JSON string

        It attempts multiple decode paths and returns the deserialized object
        (e.g. python structure or weights dict). On failure it raises an exception.
        """
        import base64
        import pickle
        import zlib
        try:
            # If it's a str, assume base64 encoded
            if isinstance(encoded_weights, str):
                try:
                    raw = base64.b64decode(encoded_weights)
                except Exception:
                    # Not base64: maybe plain JSON string
                    try:
                        import json
                        return json.loads(encoded_weights)
                    except Exception:
                        raise

            elif isinstance(encoded_weights, (bytes, bytearray)):
                raw = bytes(encoded_weights)
            else:
                # Unknown type - return as-is
                return encoded_weights

            # Try to unpickle directly
            try:
                return pickle.loads(raw)
            except Exception:
                pass

            # Try decompression then unpickle
            try:
                decompressed = zlib.decompress(raw)
                try:
                    return pickle.loads(decompressed)
                except Exception:
                    # try JSON
                    try:
                        import json
                        return json.loads(decompressed.decode('utf-8'))
                    except Exception:
                        pass
            except Exception:
                pass

            # Finally, try to interpret as UTF-8 JSON
            try:
                import json
                return json.loads(raw.decode('utf-8'))
            except Exception as e:
                raise ValueError(f"Unable to decode weights: {e}")

        except Exception as e:
            self.logger.error(f"Error in decrypt_weights: {str(e)}")
            raise