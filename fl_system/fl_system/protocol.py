"""Compatibility wrapper for the canonical protocol implementation.

This file provides a backward-compatible shim that re-exports the canonical
implementation located at ``fl_system.protocol``. It intentionally does not
replace the module object in ``sys.modules`` to avoid circular import issues
that can occur when both a nested and a top-level module share the same name.
"""
import enum
import json
import time
import socket
import logging
import hashlib
import threading
from threading import Lock
from typing import Tuple, Optional, Dict, Any, List, Union
import os
import base64
import pickle
import zlib
from datetime import datetime
from cryptography.fernet import Fernet
import cryptography.fernet
import cryptography.exceptions
from .heartbeat import HeartbeatManager

from typing import Any
_server_key = None
_key_lock = threading.Lock()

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
    def __init__(self, model=None, mode="server", logger=None, exp_dir=None):
        """Initialize protocol handler.
        
        Args:
            model: The ML model to use (optional)
            mode: Either "server" or "client"
            logger: Optional logger instance
            exp_dir: Optional experiment directory path
        """
        self.model = model
        self.mode = mode
        self.logger = logger or logging.getLogger(__name__)
        self.exp_dir = exp_dir
        self.message_lock = threading.Lock()
        self.clients = {}
        self._message_seq = 0  # Initialize sequence counter
        self._expected_seq = 0  # Initialize expected sequence counter for receiving
        self.last_cleanup = time.time()  # For client cleanup tracking
        
        # Initialize synchronization primitives
        self._seq_lock = threading.Lock()
        self._socket_locks = {}
        self._socket_locks_lock = threading.Lock()
        self.clients_lock = threading.Lock()
        self.message_lock = threading.Lock()
        self._queue_lock = threading.Lock()
        
        # Initialize experiment directory if provided
        if exp_dir:
            self.setup_experiment_dir(exp_dir)
            
        # Initialize message handlers and related components
        self._init_message_handlers()
        
    def _get_next_sequence(self) -> int:
        """Get the next message sequence number in a thread-safe way."""
        with self._seq_lock:
            self._message_seq += 1
            return self._message_seq
            
    def setup_experiment_dir(self, exp_dir):
        """Set up experiment directory and initialize encryption.
        
        Args:
            exp_dir: Path to experiment directory
        """
        if not os.path.exists(exp_dir):
            os.makedirs(exp_dir, exist_ok=True)
        if not os.path.isdir(exp_dir) or not os.access(exp_dir, os.W_OK):
            raise OSError(f"Cannot access or write to experiment directory: {exp_dir}")
            
        self.exp_dir = exp_dir
        
        # Set up logging in experiment directory
        log_file = os.path.join(exp_dir, 'protocol.log')
        file_handler = logging.FileHandler(log_file)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - [%(threadName)s] %(message)s')
        file_handler.setFormatter(formatter)
        self.logger.addHandler(file_handler)
        self.logger.debug(f"Initialized experiment directory: {exp_dir}")
        
        # Initialize encryption
        try:
            global _server_key
            key_path = os.path.join(exp_dir, '.key')
            
            if self.mode == "server":
                print("[ENCRYPTION] Server mode - initializing encryption")
                with _key_lock:
                    # Try to load existing key first
                    if os.path.exists(key_path):
                        try:
                            with open(key_path, 'rb') as f:
                                loaded_key = f.read()
                            # Validate key format
                            Fernet(loaded_key)  # This will raise an error if key is invalid
                            _server_key = loaded_key
                            print(f"[ENCRYPTION] Server loaded existing key, hash: {hashlib.sha256(_server_key).hexdigest()[:8]}")
                        except Exception as e:
                            print(f"[ENCRYPTION] Existing key invalid, generating new one: {e}")
                            _server_key = None
                    
                    # Generate new key if needed
                    if _server_key is None:
                        print("[ENCRYPTION] Generating new server key")
                        _server_key = Fernet.generate_key()
                        try:
                            # Save key to file
                            with open(key_path, 'wb') as f:
                                f.write(_server_key)
                            os.chmod(key_path, 0o600)
                            print(f"[ENCRYPTION] Saved new key with hash: {hashlib.sha256(_server_key).hexdigest()[:8]}")
                        except Exception as e:
                            self.logger.error(f"[ENCRYPTION] Failed to save key: {e}")
                            raise
                    
                    self.key = _server_key
                    print(f"[ENCRYPTION] Using server key with hash: {hashlib.sha256(self.key).hexdigest()[:8]}")
            else:
                print("[ENCRYPTION] Client mode - preparing encryption")
                # Client always starts fresh without a key
                self.key = None
                self.cipher_suite = None
                
                # Clean up any old key files
                if os.path.exists(key_path):
                    print("[ENCRYPTION] Removing old client key")
                    try:
                        os.remove(key_path)
                    except Exception as e:
                        self.logger.warning(f"[ENCRYPTION] Failed to remove old key: {e}")
                        
                print("[ENCRYPTION] Client ready for key exchange from server")
                self.logger.info("[ENCRYPTION] Client initialized without key - waiting for server handshake")

            # Validate key format only when a key is present (clients start without a key)
            if self.key is not None and not isinstance(self.key, (bytes, bytearray)):
                self.logger.error(f"[ENCRYPTION] Invalid key type: {type(self.key)}")
                raise ValueError("Encryption key must be bytes")
                
            # Initialize Fernet cipher suite only if we have a key
            if self.key is not None:
                try:
                    print(f"[ENCRYPTION] Initializing with key (first 10 bytes): {self.key[:10]}")
                    self.cipher_suite = Fernet(self.key)
                    key_hash = hashlib.sha256(self.key).hexdigest()[:8]
                    self.logger.info(f"[ENCRYPTION] Successfully initialized with key hash: {key_hash}")
                    print(f"[ENCRYPTION] Successfully initialized with key hash: {key_hash}")
                except (ValueError, TypeError) as e:
                    self.logger.error(f"[ENCRYPTION] Invalid key format: {e}")
                    print(f"[ENCRYPTION ERROR] Invalid key format: {e}")
                    raise ValueError(f"Invalid encryption key format: {e}")
            else:
                self.cipher_suite = None
                print("[ENCRYPTION] No key provided - waiting for server key")

        except Exception as e:
            self.logger.error(f"[ENCRYPTION] Initialization failed: {e}")
            print(f"[ENCRYPTION ERROR] Failed to initialize: {e}")
            self.cipher_suite = None
            self.key = None
    
        
    def send_model_update(self, sock: socket.socket, weights, model_metrics=None, timeout: int = 180) -> bool:
        """Send model weights update to the server."""
        try:
            if not sock:
                raise ValueError("Socket cannot be None")
            
            message = {
                "type": MessageType.MODEL_UPDATE.value,
                "payload": {
                    "weights": weights,
                    "metrics": model_metrics or {}
                }
            }
            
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
            print(f"[RECEIVE] Waiting for message with {timeout}s timeout")
            # Get message length
            length_bytes = sock.recv(4)
            if not length_bytes:
                print("[RECEIVE ERROR] Connection closed - no length received")
                return False, None
            length = int.from_bytes(length_bytes, byteorder='big')
            print(f"[RECEIVE] Expecting message of {length} bytes")
            
            # Get full message
            message_bytes = b''
            while len(message_bytes) < length:
                remaining = length - len(message_bytes)
                print(f"[RECEIVE] Receiving chunk ({remaining} bytes remaining)")
                chunk = sock.recv(min(4096, remaining))
                if not chunk:
                    print("[RECEIVE ERROR] Connection closed during message receive")
                    return False, None
                message_bytes += chunk
                print(f"[RECEIVE] Received {len(chunk)} bytes")
                
            print("[RECEIVE] Decoding message bytes")
            try:
                decoded = message_bytes.decode('utf-8')
                print(f"[RECEIVE] Successfully decoded {len(decoded)} characters")
            except UnicodeDecodeError as e:
                print(f"[RECEIVE ERROR] UTF-8 decode failed: {str(e)}")
                print(f"[RECEIVE DEBUG] First 100 bytes: {message_bytes[:100]}")
                raise
                
            try:
                message = json.loads(decoded)
                print("[RECEIVE] Successfully parsed JSON message")
            except json.JSONDecodeError as e:
                print(f"[RECEIVE ERROR] JSON parse failed: {str(e)}")
                print(f"[RECEIVE DEBUG] Message start: {decoded[:100]}")
                raise
            
            # Validate message structure
            if not isinstance(message, dict):
                print(f"[RECEIVE ERROR] Invalid message type: {type(message)}")
                raise ValueError("Message must be a dictionary")
            
            # Only type and payload are strictly required
            required_fields = {'type', 'payload'}
            missing_fields = required_fields - set(message.keys())
            if missing_fields:
                print(f"[RECEIVE ERROR] Missing fields: {missing_fields}")
                print(f"[RECEIVE DEBUG] Available fields: {list(message.keys())}")
                raise ValueError(f"Message missing required fields: {missing_fields}")

            msg_type = message.get('type')
            print(f"[RECEIVE] Message type: {msg_type}")
            
            # Enhanced message validation
            if msg_type in ['handshake_init', 'handshake_response']:
                print("[HANDSHAKE] Validating encryption parameters")
                try:
                    key_hash = message.get('payload', {}).get('key_hash')
                    if key_hash:
                        local_hash = hashlib.sha256(self.key).hexdigest()[:8]
                        if key_hash != local_hash:
                            print(f"[HANDSHAKE WARNING] Key hash mismatch: local={local_hash}, remote={key_hash}")
                            self.logger.warning(f"Key hash mismatch in handshake: local={local_hash}, remote={key_hash}")
                except Exception as e:
                    print(f"[HANDSHAKE ERROR] Key validation failed: {e}")
            
            # Add timestamp if missing
            if 'timestamp' not in message:
                message['timestamp'] = time.time()
            else:
                # Validate timestamp if present
                try:
                    msg_time = float(message['timestamp'])
                    time_diff = abs(time.time() - msg_time)
                    if time_diff > 300:  # 5 minutes
                        print(f"[WARNING] Large time difference: {time_diff:.1f}s")
                        self.logger.warning(f"Message has suspicious timestamp (diff: {time_diff:.1f}s)")
                except ValueError as e:
                    print(f"[ERROR] Invalid timestamp format: {message['timestamp']}")
            
            # Enhanced sequence handling
            if 'sequence' in message:
                try:
                    seq = int(message['sequence'])
                    exp_seq = getattr(self, '_expected_seq', 0)
                    if seq != exp_seq:
                        print(f"[WARNING] Sequence mismatch: got={seq}, expected={exp_seq}")
                except ValueError:
                    print(f"[ERROR] Invalid sequence number: {message['sequence']}")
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
            # Initialize encryption
            self._init_encryption()
            if not self.cipher_suite:
                self.logger.error("Failed to initialize encryption")
                return False, None

            # Send handshake init with enhanced server info and encryption key
            init_msg = {
                'type': MessageType.HANDSHAKE_INIT.value,
                'timestamp': time.time(),
                'payload': {
                    'server_time': time.time(),
                    'version': '1.0',
                    'protocol_version': '1.0',
                    'mode': 'server',
                    'server_id': hashlib.sha256(str(time.time()).encode()).hexdigest()[:8],
                    'encryption_key': self.cipher_suite.key.decode('utf-8')
                }
            }
            if not self.send_message(sock, init_msg):
                self.logger.error("Failed to send handshake init")
                return False, None
                
            # Wait for response with better validation
            success, msg = self.receive_message(sock)
            if not success or msg.get('type') != MessageType.HANDSHAKE_RESPONSE.value:
                self.logger.error(f"Invalid handshake response: success={success}, type={msg.get('type') if msg else None}")
                return False, None
                
            # Generate client ID and complete handshake
            client_id = f"client_{int(time.time() * 1000)}"
            session_token = hashlib.sha256(f"{client_id}:{time.time()}".encode()).hexdigest()
            
            # Send completion with more secure session token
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
                self.logger.error("Failed to send handshake completion")
                return False, None
            
            # Initialize client state
            with self.clients_lock:
                self.clients[client_id] = {
                    'id': client_id,
                    'address': sock.getpeername(),
                    'connected': True,
                    'last_heartbeat': time.time(),
                    'session_token': session_token,
                    'connection_time': datetime.now().isoformat(),
                    'handshake_complete': True
                }
                
            self.logger.info(f"Handshake completed successfully for client {client_id}")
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
            # If server provided an encryption key, initialize the cipher with it
            if payload.get('encryption_key'):
                try:
                    key = payload['encryption_key'].encode('utf-8')
                    self.encryption_key = key
                    self.cipher_suite = Fernet(key)
                    self.logger.debug("Client encryption initialized with server key")
                except Exception as e:
                    self.logger.error(f"Failed to initialize encryption with server key: {str(e)}")
                    return False
                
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

    def receive_global_model(self, sock: socket.socket, timeout: int = 120) -> dict:
        """Wait for and receive a global model update from the server.
        
        Args:
            sock: Socket connection to use for receiving
            timeout: Maximum time to wait for the update in seconds
            
        Returns:
            Dictionary containing the model weights and metadata, or None if timeout/error
            
        Note: Uses the provided socket for communication
        """
        if not sock:
            print("[GLOBAL MODEL] Error: No socket provided")
            return None
            
        print(f"[GLOBAL MODEL] Waiting for update with {timeout}s timeout")
        try:
            success, msg = self.receive_message(sock, timeout=timeout)
            if not success:
                print("[GLOBAL MODEL] Failed to receive message")
                return None
                
            msg_type = msg.get('type')
            print(f"[GLOBAL MODEL] Received message type: {msg_type}")
            
            if msg_type != MessageType.GLOBAL_MODEL.value:
                print(f"[GLOBAL MODEL] Unexpected message type: {msg_type}")
                self.logger.warning(f"Unexpected message type while waiting for global model: {msg_type}")
                return None
                
            payload = msg.get('payload', {})
            if not isinstance(payload, dict):
                print(f"[GLOBAL MODEL] Invalid payload type: {type(payload)}")
                return None
                
            weights = payload.get('weights')
            if not weights:
                print("[GLOBAL MODEL] No weights found in update")
                self.logger.error("No weights found in global model update")
                return None
                
            print(f"[GLOBAL MODEL] Received weights of type: {type(weights)}")
                
            # Decrypt if encrypted
            if hasattr(self, 'cipher_suite') and self.cipher_suite:
                try:
                    print("[GLOBAL MODEL] Decrypting weights")
                    weights = self.decrypt_weights(weights)
                    print("[GLOBAL MODEL] Successfully decrypted weights")
                except Exception as e:
                    print(f"[GLOBAL MODEL] Decryption failed: {str(e)}")
                    self.logger.error(f"Failed to decrypt global model weights: {e}")
                    return None
                    return None
                    
            return {
                'weights': weights,
                'round': msg.get('payload', {}).get('round', 0),
                'metadata': msg.get('payload', {}).get('metadata', {})
            }
        except Exception as e:
            self.logger.error(f"Error receiving global model: {str(e)}")
            return None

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

            # Determine raw bytes for weights (test may pass compressed bytes already)
            if isinstance(weights, (bytes, bytearray)):
                raw = bytes(weights)
            else:
                pickled = pickle.dumps(weights)
                raw = zlib.compress(pickled)

            # Encrypt if possible
            encoded = None
            if hasattr(self, 'cipher_suite') and self.cipher_suite:
                try:
                    encrypted = self.cipher_suite.encrypt(raw)
                    encoded = base64.b64encode(encrypted).decode('utf-8')
                except Exception as e:
                    self.logger.error(f"Encryption failed: {e}, falling back to unencrypted")

            if encoded is None:
                encoded = base64.b64encode(raw).decode('utf-8')

            # Prepare and send the message
            message = {
                'type': MessageType.MODEL_UPDATE.value,
                'timestamp': time.time(),
                'payload': {
                    'round': round_num,
                    'weights': encoded,
                    'metrics': metrics or {}
                }
            }

            if not self.send_message(sock, message):
                self.logger.error("Failed to send model_update message")
                return False
                return False

            # Wait for initial ack (non-blocking with timeout)
            success, ack = self.receive_message(sock, timeout=timeout)
            if not success or not ack:
                # Could be that server processes asynchronously; treat as failure
                self.logger.error("No acknowledgment received for model_update")
                return False

            ack_type = ack.get('type')
            print(f"[PROTOCOL] Received ack type: {ack_type}")
            
            # Handle connection test specially
            if ack_type == 'connection_test':
                print("[PROTOCOL] Responding to connection test")
                self.send_message(sock, {
                    'type': 'connection_test_response',
                    'timestamp': time.time()
                })
                # Wait for real ack
                success, ack = self.receive_message(sock, timeout=timeout)
                if not success or not ack:
                    self.logger.error("No acknowledgment received after connection test")
                    return False
                ack_type = ack.get('type')
                
            # Validate ack type
            if ack_type not in (MessageType.MODEL_UPDATE_ACK.value, 'model_update_ack', 'heartbeat_response'):
                self.logger.warning(f"Unexpected ack type for model_update: {ack_type}")
                print(f"[PROTOCOL ERROR] Unexpected ack: {ack_type}")
                return False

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

    def get_connected_clients(self) -> List[str]:
        """Get a list of currently connected client IDs."""
        with self.message_lock:
            return list(self.clients.keys())
            
    def _handle_register(self, client_id: str, message: Dict[str, Any]) -> bool:
        """Handle client registration."""
        try:
            with self.message_lock:
                if client_id not in self.clients:
                    self.clients[client_id] = {'registered': True, 'last_heartbeat': time.time()}
                    self.logger.info(f"Client {client_id} registered successfully")
                    return True
                return False
        except Exception as e:
            self.logger.error(f"Error handling register message: {str(e)}")
            return False
            
    def _handle_model_init(self, client_id: str, message: Dict[str, Any]) -> bool:
        """Handle model initialization request."""
        try:
            if self.model is None:
                self.logger.error("No model available for initialization")
                return False
            return True
        except Exception as e:
            self.logger.error(f"Error handling model init: {str(e)}")
            return False
            
    def _handle_heartbeat(self, client_id: str, message: Dict[str, Any]) -> bool:
        """Handle client heartbeat."""
        try:
            with self.message_lock:
                if client_id in self.clients:
                    self.clients[client_id]['last_heartbeat'] = time.time()
                    return True
                return False
        except Exception as e:
            self.logger.error(f"Error handling heartbeat: {str(e)}")
            return False
            
    def _handle_model_update(self, client_id: str, message: Dict[str, Any]) -> bool:
        """Handle model update from client."""
        try:
            weights = message.get('payload', {}).get('weights')
            if weights is None:
                self.logger.error("No weights in model update message")
                return False
                
            metrics = message.get('payload', {}).get('metrics', {})
            with self.message_lock:
                if client_id in self.clients:
                    self.client_weights.append((client_id, weights, metrics))
                    return True
                return False
        except Exception as e:
            self.logger.error(f"Error handling model update: {str(e)}")
            return False
            
    def _handle_disconnect(self, client_id: str, message: Dict[str, Any]) -> bool:
        """Handle client disconnect."""
        try:
            with self.message_lock:
                if client_id in self.clients:
                    del self.clients[client_id]
                    self.logger.info(f"Client {client_id} disconnected")
                    return True
                return False
        except Exception as e:
            self.logger.error(f"Error handling disconnect: {str(e)}")
            return False
            
    def _handle_handshake_init(self, client_id: str, message: Dict[str, Any]) -> bool:
        """Handle handshake initialization."""
        try:
            if self.mode == "client":
                # Client initializing handshake
                self.logger.info("[HANDSHAKE] Initializing handshake with server")
                print("[HANDSHAKE] Starting server handshake")
                return True
            else:
                # Server shouldn't handle this directly - it has its own handler
                self.logger.error("[HANDSHAKE] Server received unexpected handshake init")
                return False
        except Exception as e:
            self.logger.error(f"[HANDSHAKE] Error in handshake init: {e}")
            return False
        
    def _handle_handshake_response(self, client_id: str, message: Dict[str, Any]) -> bool:
        """Handle handshake response for client."""
        try:
            payload = message.get('payload', {})
            if 'encryption_key' in payload:
                print("[HANDSHAKE] Processing server encryption key")
                # Decode and set up encryption key from server
                key_bytes = base64.b64decode(payload['encryption_key'])
                received_hash = payload.get('key_hash')
                actual_hash = hashlib.sha256(key_bytes).hexdigest()[:8]
                
                print(f"[HANDSHAKE] Received key with hash: {received_hash}")
                print(f"[HANDSHAKE] Validated key hash: {actual_hash}")
                
                if received_hash and received_hash != actual_hash:
                    self.logger.error(f"[HANDSHAKE] Key hash mismatch! Expected {received_hash}, got {actual_hash}")
                    return False
                    
                # Set up encryption with new key
                self.key = key_bytes
                self.cipher_suite = Fernet(self.key)
                print(f"[HANDSHAKE] Successfully set up encryption with hash: {actual_hash}")
                self.logger.info(f"[HANDSHAKE] Set up encryption with key hash: {actual_hash}")
                return True
            else:
                self.logger.error("[HANDSHAKE] No encryption key in handshake response")
                return False
        except Exception as e:
            self.logger.error(f"[HANDSHAKE] Error processing handshake response: {e}")
            return False
        
    def _handle_handshake_complete(self, client_id: str, message: Dict[str, Any]) -> bool:
        """Handle handshake completion."""
        return True

    def _init_message_handlers(self):
        """Initialize message handlers and related components."""
        try:
            self._queue_lock = Lock()  # Lock for message queue
            self._message_queue = []  # Queue for handling message order

            # Start heartbeat manager with message queue awareness
            if hasattr(self, 'heartbeat_manager'):
                self.heartbeat_manager.set_message_queue(self._message_queue, self._queue_lock)
                self.heartbeat_manager.start()

            # Initialize client_weights storage
            self.client_weights = []

            # Message handlers
            self.message_handlers = {
                MessageType.REGISTER.value: self._handle_register,
                MessageType.MODEL_INIT.value: self._handle_model_init,
                MessageType.HEARTBEAT.value: self._handle_heartbeat,
                MessageType.MODEL_UPDATE.value: self._handle_model_update,
                MessageType.DISCONNECT.value: self._handle_disconnect,
                MessageType.HANDSHAKE_INIT.value: self._handle_handshake_init,
                MessageType.HANDSHAKE_RESPONSE.value: self._handle_handshake_response,
                MessageType.HANDSHAKE_COMPLETE.value: self._handle_handshake_complete
            }
        except Exception as e:
            raise RuntimeError(f"Failed to initialize message handlers: {str(e)}")
        
    def register_client(self, client_id: str, client_info: Dict[str, Any]) -> bool:
        """
        Register a new client with the server.
        
        Args:
            client_id: Unique client identifier
            client_info: Dictionary containing client information including:
                - address: (host, port) tuple or string representation
                - metadata: Additional client metadata
        """
        with self.clients_lock:
            if client_id in self.clients:
                self.logger.warning(f"Client {client_id} already registered")
                return False
            
            # Extract address from client_info
            address = client_info.get('address')
            if isinstance(address, tuple):
                host, port = address
            elif isinstance(address, str):
                host, port = address.replace('(', '').replace(')', '').split(',')
                port = int(port)
            else:
                self.logger.error(f"Invalid address format: {address}")
                return False
                
            self.clients[client_id] = {
                'id': client_id,
                'address': (host, port),
                'connected': True,
                'last_heartbeat': time.time(),
                'metadata': client_info.get('metadata', {}),
                'updates_received': 0,
                'connection_time': datetime.now().isoformat(),
                'training_config': client_info.get('training_config', {}),
                'handshake_complete': client_info.get('handshake_complete', True),
                'session_id': client_info.get('session_id')
            }
            
            self.logger.info(f"Client {client_id} registered successfully from {host}:{port}")
            return True
            
    def update_heartbeat(self, client_id: str) -> bool:
        """Update client heartbeat timestamp."""
        with self.clients_lock:
            if client_id not in self.clients:
                return False
            self.clients[client_id]['last_heartbeat'] = time.time()
            self.clients[client_id]['connected'] = True
            return True
    
    def get_connected_clients(self) -> List[str]:
        """Get list of currently connected client IDs."""
        with self.clients_lock:
            return [cid for cid, info in self.clients.items() if info.get('connected', False)]
            
    def cleanup_disconnected_clients(self) -> List[str]:
        """Enhanced cleanup of disconnected clients with better state management."""
        current_time = time.time()
        disconnected = []
        warned = []
        
        # Minimum interval between cleanups
        if current_time - self.last_cleanup < 5:
            return []
            
        with self.clients_lock:
            for client_id, info in list(self.clients.items()):
                time_since_heartbeat = current_time - info['last_heartbeat']
                # Use explicit heartbeat_timeout if present, otherwise fall back to manager timeout
                hb_timeout = getattr(self, 'heartbeat_timeout', None) or getattr(self.heartbeat_manager, 'timeout', 30.0)
                warning_threshold = float(hb_timeout) * 0.7  # 70% of timeout
                
                # Warning phase - client might be having issues
                if time_since_heartbeat > warning_threshold and info['connected']:
                    warned.append(client_id)
                    self.logger.warning(f"Client {client_id} may be disconnected - no heartbeat for {time_since_heartbeat:.1f}s")
                    
                # Disconnection phase
                if time_since_heartbeat > float(hb_timeout):
                    if info['connected']:
                        self.logger.warning(f"Client {client_id} disconnected (timeout after {time_since_heartbeat:.1f}s)")
                        info['connected'] = False
                        info['disconnect_time'] = current_time
                        info['disconnect_reason'] = 'heartbeat_timeout'
                        disconnected.append(client_id)
                        
                # Cleanup phase - remove very old disconnected clients
                elif not info['connected']:
                    disconnect_time = info.get('disconnect_time', 0)
                    if current_time - disconnect_time > 300:  # 5 minutes
                        self.logger.info(f"Removing long-disconnected client {client_id}")
                        del self.clients[client_id]
                        
        # Log cleanup summary
        if warned or disconnected:
            self.logger.info(f"Connection monitor: {len(warned)} clients warned, {len(disconnected)} disconnected")
                        
        self.last_cleanup = current_time
        return disconnected
        
    def send_with_length(self, sock: socket.socket, data: bytes) -> bool:
        """Send data with length prefix."""
        try:
            length = len(data)
            length_bytes = length.to_bytes(4, byteorder='big')
            sock.sendall(length_bytes + data)
            return True
        except Exception as e:
            self.logger.error(f"Error sending data: {str(e)}")
            return False

    def receive_with_length(self, sock: socket.socket, timeout: float = 30) -> Optional[bytes]:
        """Receive data with length prefix."""
        try:
            sock.settimeout(timeout)
            
            # Receive length prefix
            length_bytes = b''
            while len(length_bytes) < 4:
                chunk = sock.recv(4 - len(length_bytes))
                if not chunk:
                    return None
                length_bytes += chunk
                
            message_length = int.from_bytes(length_bytes, byteorder='big')
            
            # Receive actual message
            message_bytes = b''
            while len(message_bytes) < message_length:
                remaining = message_length - len(message_bytes)
                chunk = sock.recv(min(8192, remaining))
                if not chunk:
                    return None
                message_bytes += chunk
                
            return message_bytes
            
        except socket.timeout:
            self.logger.warning("Socket timeout while receiving data")
            return None
        except Exception as e:
            self.logger.error(f"Error receiving data: {str(e)}")
            return None

    def send_message(self, client_socket: socket.socket, message: Union[Dict, str, MessageType], payload: Optional[Dict] = None) -> bool:
        """
        Send a message to a client socket with enhanced error handling and validation.

        This helper accepts either:
        - (client_socket, message_dict) where message_dict is the full message to send
        - (client_socket, message_type, payload) where message_type is a MessageType or string

        Messages are sent as a 4-byte big-endian length prefix followed by UTF-8 JSON.
        
        Args:
            client_socket: The socket to send the message through
            message: The message to send (dict, MessageType enum, or string type)
            payload: Optional payload when using MessageType or string type
            
        Returns:
            bool: True if message was sent successfully, False otherwise
            
        Raises:
            ValueError: If message format is invalid
            ConnectionError: If socket is closed or connection lost
        """
        if not client_socket:
            raise ValueError("Socket cannot be None")
            
        if client_socket.fileno() == -1:
            raise ConnectionError("Socket is closed")
            
        try:
            # Validate socket before sending
            try:
                client_socket.getpeername()
            except Exception:
                raise ConnectionError("Socket connection lost")
            
            # Build and validate message
            try:
                if isinstance(message, dict):
                    # Accept legacy dicts that may omit 'payload'/'timestamp'/'sequence'
                    msg_to_send = dict(message)  # shallow copy to avoid mutating caller's dict
                    if 'type' not in msg_to_send:
                        raise ValueError("Message dict must contain 'type' key")
                    # Ensure payload exists
                    if 'payload' not in msg_to_send:
                        msg_to_send['payload'] = {}
                    # Ensure timestamp and sequence are present
                    if 'timestamp' not in msg_to_send:
                        msg_to_send['timestamp'] = time.time()
                    if 'sequence' not in msg_to_send:
                        # Use thread-safe sequence generator
                        msg_to_send['sequence'] = self._get_next_sequence()
                elif isinstance(message, MessageType):
                    msg_to_send = {
                        'type': message.value,
                        'payload': payload or {},
                        'timestamp': time.time(),
                        'sequence': self._get_next_sequence()
                    }
                elif isinstance(message, str):
                    msg_to_send = {
                        'type': message,
                        'payload': payload or {},
                        'timestamp': time.time(),
                        'sequence': self._get_next_sequence()
                    }
                elif isinstance(message, tuple) and len(message) == 2:
                    success, response = message
                    msg_to_send = response if isinstance(response, dict) else {
                        'type': str(success),
                        'payload': response if response is not None else {},
                        'timestamp': time.time(),
                        'sequence': self._get_next_sequence()
                    }
                else:
                    raise ValueError(f"Invalid message format: {type(message)}")
                
                
                # Validate message size
                max_size = getattr(self, 'max_message_size', 100 * 1024 * 1024)  # 100MB default
                msg_size = len(str(msg_to_send))
                if msg_size > max_size:
                    raise ValueError(f"Message size ({msg_size} bytes) exceeds maximum allowed ({max_size} bytes)")
                    
            except Exception as e:
                raise ValueError(f"Message validation failed: {str(e)}")

            # Serialize with improved error handling
            try:
                serialized = json.dumps(msg_to_send, default=str).encode('utf-8')
            except (TypeError, ValueError, json.JSONDecodeError) as e:
                raise ValueError(f"Message serialization failed: {str(e)}")

            # Log message details
            try:
                preview = serialized[:200].decode('utf-8', errors='replace')
                self.logger.debug(f"Sending message type={msg_to_send.get('type')}, "
                                f"length={len(serialized)}, sequence={self._message_seq}")
                if self.logger.isEnabledFor(logging.DEBUG):
                    self.logger.debug(f"Message preview: {preview}")
            except Exception as e:
                self.logger.warning(f"Failed to log message preview: {str(e)}")

            # Send with timeout and chunking for large messages
            try:
                length_bytes = len(serialized).to_bytes(4, byteorder='big')
                chunk_size = 8192  # 8KB chunks

                # Acquire a per-socket send lock to serialize writes from multiple threads
                fileno = client_socket.fileno()
                if fileno == -1:
                    raise ConnectionError("Socket is closed")

                # Get or create the lock for this socket
                with self._socket_locks_lock:
                    lock = self._socket_locks.get(fileno)
                    if lock is None:
                        lock = Lock()
                        self._socket_locks[fileno] = lock

                with lock:
                    # Send length prefix using sendall to ensure the 4 bytes are sent
                    client_socket.sendall(length_bytes)

                    # Send message in chunks
                    offset = 0
                    while offset < len(serialized):
                        chunk = serialized[offset:offset + chunk_size]
                        sent = client_socket.send(chunk)
                        if sent == 0:
                            raise ConnectionError("Socket connection broken")
                        offset += sent

                return True

            except (socket.error, ConnectionError) as e:
                # If a socket error occurs, attempt to clean up its lock entry
                try:
                    fileno = client_socket.fileno()
                    with self._socket_locks_lock:
                        if fileno in self._socket_locks:
                            try:
                                del self._socket_locks[fileno]
                            except Exception:
                                pass
                except Exception:
                    pass
                raise ConnectionError(f"Failed to send message: {str(e)}")

        except (ValueError, ConnectionError) as e:
            self.logger.error(str(e))
            raise  # Re-raise these specific exceptions
        except Exception as e:
            self.logger.error(f"Unexpected error in send_message: {str(e)}")
            return False
        finally:
            # Reset socket timeout to default
            try:
                client_socket.settimeout(self.message_timeout)
            except:
                pass

    def receive_message(self, client_socket: socket.socket, timeout: float = 30) -> Tuple[bool, Dict]:
        """
        Receive and parse a message from a client socket with enhanced validation and security.
        
        Args:
            client_socket: Connected client socket
            timeout: Timeout in seconds
            
        Returns:
            Tuple of (success, message_dict)
            
        Raises:
            ValueError: If socket is invalid or message format is incorrect
            ConnectionError: If connection is lost
            TimeoutError: If receive times out
        """
        if not client_socket:
            raise ValueError("Socket cannot be None")
            
        if client_socket.fileno() == -1:
            raise ConnectionError("Socket is closed")
            
        try:
            # Validate socket is connected
            try:
                client_socket.getpeername()
            except:
                raise ConnectionError("Socket connection lost")
            
            # Set socket timeout and configure for receiving
            original_timeout = client_socket.gettimeout()
            try:
                client_socket.settimeout(timeout)
                
                # First receive message length (4 bytes)
                length_data = b''
                while len(length_data) < 4:
                    try:
                        chunk = client_socket.recv(4 - len(length_data))
                        if not chunk:  # Connection closed
                            raise ConnectionError("Connection closed while receiving length")
                        length_data += chunk
                    except socket.timeout:
                        raise TimeoutError("Timeout while receiving message length")
                    except socket.error as e:
                        raise ConnectionError(f"Socket error while receiving length: {str(e)}")
                
                message_length = int.from_bytes(length_data, byteorder='big')
                
                # Validate message size
                max_size = getattr(self, 'max_message_size', 100 * 1024 * 1024)  # 100MB default
                if message_length <= 0 or message_length > max_size:
                    raise ValueError(f"Invalid message length: {message_length}")
                
                # Receive the actual message with progress tracking
                message_data = bytearray(message_length)
                view = memoryview(message_data)
                bytes_received = 0
                start_time = time.time()
                
                while bytes_received < message_length:
                    try:
                        chunk_size = min(8192, message_length - bytes_received)
                        bytes_read = client_socket.recv_into(view[bytes_received:bytes_received + chunk_size], chunk_size)
                        
                        if bytes_read == 0:  # Connection closed
                            raise ConnectionError("Connection closed while receiving message")
                            
                        bytes_received += bytes_read
                        
                        # Log progress for large messages
                        if message_length > 1024*1024 and time.time() - start_time > 1.0:  # > 1MB and > 1 second
                            progress = (bytes_received / message_length) * 100
                            transfer_rate = bytes_received / (time.time() - start_time) / 1024  # KB/s
                            self.logger.debug(f"Receiving message: {progress:.1f}% ({transfer_rate:.1f} KB/s)")
                            
                    except socket.timeout:
                        raise TimeoutError(f"Timeout while receiving message data ({bytes_received}/{message_length} bytes received)")
                    except socket.error as e:
                        raise ConnectionError(f"Socket error while receiving data: {str(e)}")
                
                # Log receipt details
                try:
                    duration = time.time() - start_time
                    rate = (message_length / duration / 1024) if duration > 0 else 0
                    preview = message_data[:200].decode('utf-8', errors='replace')
                    
                    self.logger.debug(
                        f"Received message: {message_length} bytes in {duration:.1f}s ({rate:.1f} KB/s)\n"
                        f"Preview: {preview}"
                    )
                except Exception as e:
                    self.logger.warning(f"Failed to log message details: {str(e)}")
                
                # Parse and validate message
                try:
                    # First try parsing as plain JSON
                    try:
                        message = json.loads(message_data.decode('utf-8'))
                    except json.JSONDecodeError:
                        # If that fails, try decryption
                        try:
                            decrypted = self.cipher_suite.decrypt(message_data)
                            message = json.loads(decrypted.decode('utf-8'))
                        except Exception as e:
                            raise ValueError(f"Failed to decrypt/parse message: {str(e)}")
                    
                    # Validate message structure
                    if not isinstance(message, dict):
                        message = {"type": "unknown", "payload": message}
                    
                    # Ensure minimum message structure
                    if 'type' not in message:
                        message['type'] = 'unknown'
                    if 'payload' not in message:
                        message['payload'] = {}
                    
                    # Add timestamp if missing
                    if 'timestamp' not in message:
                        message['timestamp'] = time.time()
                        self.logger.debug("Added missing timestamp to received message")
                    
                    # Validate timestamp
                    msg_time = float(message['timestamp'])
                    time_diff = abs(time.time() - msg_time)
                    if time_diff > 300:  # 5 minutes
                        self.logger.warning(f"Message has suspicious timestamp (diff: {time_diff:.1f}s)")
                        
                    # Validate sequence if present
                    if 'sequence' in message:
                        expected_seq = getattr(self, '_expected_seq', 0)
                        actual_seq = int(message['sequence'])
                        if actual_seq != expected_seq:
                            self.logger.warning(f"Message sequence mismatch: expected {expected_seq}, got {actual_seq}")
                        self._expected_seq = actual_seq + 1
                    
                    return True, message
                    
                except (ValueError, json.JSONDecodeError) as e:
                    raise ValueError(f"Message validation failed: {str(e)}")
                    
            finally:
                # Restore original timeout
                try:
                    client_socket.settimeout(original_timeout)
                except:
                    pass
        
        except (ValueError, ConnectionError, TimeoutError) as e:
            self.logger.error(str(e))
            return False, {'error': str(e), 'type': 'error'}
            
        except Exception as e:
            self.logger.error(f"Unexpected error receiving message: {str(e)}")
            return False, {'error': 'Internal error', 'type': 'error', 'details': str(e)}

    def handle_message(self, client_id: str, message_type: str, 
                      payload: Dict, client_socket: Optional[socket.socket] = None) -> Tuple[bool, Dict]:
        """Handle incoming messages from clients with enhanced validation and tuple handling."""
        try:
            # Validate message structure and handle tuples
            if isinstance(payload, tuple):
                if len(payload) != 2:
                    self.logger.error(f"Invalid tuple length from {client_id}: {len(payload)}")
                    return False, {'error': 'Invalid tuple format'}
                success, data = payload
                if success and isinstance(data, dict):
                    payload = data
                else:
                    self.logger.error(f"Invalid tuple content from {client_id}")
                    return False, {'error': 'Invalid tuple content'}
            
            if not isinstance(payload, dict):
                self.logger.error(f"Invalid payload type from {client_id}: {type(payload)}")
                return False, {'error': 'Invalid payload format', 'details': 'Payload must be a dictionary'}
            
            # Log message receipt
            self.logger.info(f"Handling message type {message_type} from client {client_id}")
            
            # Add message timestamp and validation
            current_time = time.time()
            msg_time = payload.get('timestamp', current_time)
            if abs(current_time - msg_time) > 30:  # 30 second validity window
                self.logger.warning(f"Message from {client_id} has suspicious timestamp: {msg_time}")
            
            # Route to appropriate handler with error handling
            handler = self.message_handlers.get(message_type)
            if handler:
                try:
                    result = handler(client_id, payload, client_socket)
                    if isinstance(result, tuple) and len(result) == 2:
                        success, response = result
                        if success and not isinstance(response, dict):
                            response = {'payload': response}
                        return success, response
                    else:
                        self.logger.error(f"Handler {message_type} returned invalid format")
                        return False, {'error': 'Invalid handler response'}
                except Exception as e:
                    self.logger.error(f"Handler error for {message_type}: {str(e)}")
                    return False, {'error': f'Handler error: {str(e)}'}
            else:
                self.logger.warning(f"No handler for message type: {message_type}")
                return False, {'error': 'Unknown message type'}
                
        except Exception as e:
            self.logger.error(f"Error handling message from {client_id}: {str(e)}")
            return False, {'error': str(e)}

    def encrypt_weights(self, weights: Any) -> bytes:
        """Encrypt model weights for secure transmission."""
        try:
            # Ensure we have encryption initialized
            if not hasattr(self, 'cipher_suite') or not self.cipher_suite:
                self._init_encryption()
                if not self.cipher_suite:
                    raise RuntimeError("Encryption not available")
                    
            # Serialize and compress
            serialized = pickle.dumps(weights)
            compressed = zlib.compress(serialized)
            
            # Encrypt and encode for transport
            encrypted = self.cipher_suite.encrypt(compressed)
            encoded = base64.b64encode(encrypted)
            return encoded
            
        except Exception as e:
            self.logger.error(f"Error encrypting weights: {str(e)}")
            raise

    def decrypt_weights(self, encrypted_weights: bytes) -> Any:
        """Decrypt model weights received from client."""
        try:
            # Ensure we have encryption initialized
            if not hasattr(self, 'cipher_suite') or not self.cipher_suite:
                self._init_encryption()
                if not hasattr(self, 'cipher_suite') or not self.cipher_suite:
                    raise ValueError("Encryption initialization failed - cipher_suite not available")
                if not self.cipher_suite:
                    raise RuntimeError("Encryption not available")

            # Decode base64 if needed
            if isinstance(encrypted_weights, str):
                encrypted_weights = base64.b64decode(encrypted_weights)

            # Decrypt and decompress
            try:
                print(f"[DECRYPT] Starting decryption of {len(encrypted_weights)} bytes")
                print(f"[DECRYPT] Using key hash: {hashlib.sha256(self.key).hexdigest()[:8]}")
                self.logger.info(f"[DECRYPT] Attempting decryption with key: {self.key[:10]}... (truncated)")
                decrypted = self.cipher_suite.decrypt(encrypted_weights)
                print(f"[DECRYPT] Successfully decrypted {len(decrypted)} bytes")
            except (cryptography.fernet.InvalidToken, cryptography.exceptions.InvalidSignature) as e:
                self.logger.error("[DECRYPT] Invalid encryption token - key mismatch")
                print(f"[DECRYPT ERROR] Token validation failed with key hash: {hashlib.sha256(self.key).hexdigest()[:8]}")
                print(f"[DECRYPT ERROR] First 32 bytes of encrypted data: {encrypted_weights[:32]}")
                raise ValueError("Invalid encryption token - please verify encryption key synchronization")
            except Exception as decrypt_error:
                self.logger.error(f"[DECRYPT] Failed: {str(decrypt_error)}")
                print(f"[DECRYPT ERROR] Unexpected error: {str(decrypt_error)}")
                raise ValueError(f"Decryption failed: {str(decrypt_error)}")

            try:
                print("[DECOMPRESS] Starting decompression")
                decompressed = zlib.decompress(decrypted)
                print(f"[DECOMPRESS] Successfully decompressed from {len(decrypted)} to {len(decompressed)} bytes")
            except zlib.error as decompress_error:
                self.logger.error(f"[DECOMPRESS] Failed: {str(decompress_error)}")
                print(f"[DECOMPRESS ERROR] Data corruption detected: {str(decompress_error)}")
                print(f"[DECOMPRESS ERROR] Decrypted data size: {len(decrypted)} bytes")
                raise ValueError(f"Decompression failed - corrupted or invalid compressed data")

            try:
                weights = pickle.loads(decompressed)
                return weights
            except pickle.UnpicklingError as pickle_error:
                self.logger.error(f"Unpickling failed: {str(pickle_error)}")
                raise ValueError(f"Failed to deserialize weights - data corruption or format mismatch")
        except Exception as e:
            self.logger.error(f"Error decrypting weights: {str(e)}")
            raise
            
    def _init_encryption(self):
        """Initialize encryption for secure communication."""
        if not hasattr(self, 'cipher_suite') or not self.cipher_suite:
            try:
                key = Fernet.generate_key()
                # store the raw key so it can be shared during handshake
                self.encryption_key = key
                self.cipher_suite = Fernet(key)
                self.logger.debug("Encryption initialized successfully")
            except Exception as e:
                self.logger.error(f"Failed to initialize encryption: {str(e)}")
                self.cipher_suite = None

    def _handle_register(self, client_id: str, payload: Dict, client_socket: Optional[socket.socket] = None) -> Tuple[bool, Dict]:
        """Handle client registration."""
        self.logger.info(f"Processing registration from {client_id}")
        
        try:
            # Ensure encryption is initialized
            if not hasattr(self, 'cipher_suite') or not self.cipher_suite:
                self._init_encryption()
                
            # Extract client info from payload
            if not isinstance(payload, dict):
                self.logger.error(f"Invalid registration payload from {client_id}")
                error_response = {
                    'type': MessageType.ERROR.value,
                    'payload': {'error': 'Invalid registration format'},
                    'timestamp': time.time(),
                    'sequence': self._get_next_sequence()
                }
                if client_socket:
                    self.send_message(client_socket, error_response)
                return False, error_response

            # Log the received payload for debugging
            self.logger.debug(f"Registration payload from {client_id}: {payload}")
        except Exception as e:
            self.logger.error(f"Error processing registration payload: {str(e)}")
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {'error': str(e)},
                'timestamp': time.time()
            }
        
        # Get session token from the stored client state
        with self.clients_lock:
            if client_id not in self.clients:
                self.logger.error(f"Client {client_id} not found in registered clients")
                return False, {
                    'type': MessageType.ERROR.value,
                    'payload': {'error': 'Client not registered'},
                    'timestamp': time.time()
                }
            client_info = self.clients[client_id]
        
        # Update client info with registration details
        client_info.update({
            'type': payload.get('client_type', 'training'),
            'capabilities': payload.get('capabilities', {}),
            'metadata': payload.get('metadata', {}),
            'version': payload.get('version', '1.0'),
            'registered': True,
            'registration_time': datetime.now().isoformat()
        })
        
        # Update client record
        with self.clients_lock:
            self.clients[client_id].update(client_info)
        
        # Mark registration as successful and build response
        success = True

        # Send registration response
        try:
            response = {
                'type': MessageType.REGISTER_RESPONSE.value,
                'payload': {
                    'status': 'success',
                    'config': {
                        'client_id': client_id,
                        'max_rounds': self.model.max_rounds if hasattr(self.model, 'max_rounds') else 50,
                        'local_epochs': 1,
                        'batch_size': 32,
                        'current_round': 0,
                        'model_config': {
                            'input_dim': self.model.input_dim if hasattr(self.model, 'input_dim') else None
                        },
                        'training_config': {
                            'learning_rate': 0.001,
                            'momentum': 0.9,
                            'validation_split': 0.1
                        }
                    }
                },
                'timestamp': time.time(),
                'sequence': self._get_next_sequence()
            }

            # Log registration success
            self.logger.info(f"Client {client_id} registered successfully")

            # Send registration response
            if client_socket:
                try:
                    if not self.send_message(client_socket, response):
                        raise ConnectionError("Failed to send registration response")
                except Exception as e:
                    self.logger.error(f"Error sending registration response: {str(e)}")
                    raise

            return True, response

        except Exception as e:
            self.logger.error(f"Failed to send registration response: {str(e)}")
            error_response = {
                'type': MessageType.ERROR.value,
                'payload': {'error': 'Registration response failed'},
                'timestamp': time.time(),
                'sequence': self._get_next_sequence()
            }
            if client_socket:
                try:
                    self.send_message(client_socket, error_response)
                except:
                    pass  # Best effort to send error
            return False, error_response
            
        return False, {
            'type': MessageType.ERROR.value,
            'payload': {'error': 'Registration failed'},
            'timestamp': time.time()
        }

    def _handle_model_init(self, client_id: str, payload: Dict, client_socket: Optional[socket.socket] = None) -> Tuple[bool, Dict]:
        """Handle model initialization request."""
        self.logger.info(f"Processing model initialization from {client_id}")
        
        try:
            # Validate model init payload
            if not isinstance(payload, dict):
                raise ValueError("Invalid model init payload format")
            
            # Get client data info
            data_info = payload.get('data_info', {})
            model_info = payload.get('model_info', {})
            
            if not data_info or not model_info:
                raise ValueError("Missing data_info or model_info in payload")
                
            # Update client info with model details
            with self.clients_lock:
                if client_id in self.clients:
                    self.clients[client_id].update({
                        'data_info': data_info,
                        'model_info': model_info,
                        'training_ready': True
                    })
                    
            # Send model initialization response
            response = {
                'type': MessageType.MODEL_INIT_RESPONSE.value,
                'payload': {
                    'status': 'success',
                    'training_config': {
                        'max_rounds': 50,
                        'local_epochs': 5,
                        'batch_size': 32,
                        'current_round': 0,
                        'learning_rate': 0.001,
                        'optimizer': 'adam',
                        'optimizer_config': {
                            'beta_1': 0.9,
                            'beta_2': 0.999
                        }
                    },
                    'data_config': {
                        'features': self.model.input_dim if hasattr(self.model, 'input_dim') else 10,
                        'validation_split': 0.1
                    }
                },
                'timestamp': time.time()
            }
            return True, response
                    
        except Exception as e:
            self.logger.error(f"Error processing model init from {client_id}: {str(e)}")
            return False, {
                'type': 'error',
                'error': 'Model initialization failed',
                'details': str(e)
            }
    
    def _handle_heartbeat(self, client_id: str, payload: Dict, client_socket: Optional[socket.socket] = None) -> Tuple[bool, Dict]:
        """Handle client heartbeat."""
        if client_id not in self.clients:
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {'error': 'Unknown client'},
                'timestamp': time.time()
            }
            
        # Update heartbeat timestamp
        self.heartbeat_manager.update_client(client_id)

        # Return a standardized heartbeat response that the client expects
        return True, {
            'type': 'heartbeat_response',
            'payload': {'status': 'ok'},
            'timestamp': time.time()
        }
    
    def _handle_model_update(self, client_id: str, payload: Dict, client_socket: Optional[socket.socket] = None) -> Tuple[bool, Dict]:
        """Handle model update from client with enhanced validation."""
        try:
            # Validate client and payload
            with self.clients_lock:
                if client_id not in self.clients:
                    raise ValueError("Client not registered")
                if not self.clients[client_id].get('handshake_complete', True):
                    raise ValueError("Client handshake incomplete")
                
            if not isinstance(payload, dict):
                raise ValueError("Invalid payload format")
                
            # Standard weight handling
            if 'weights' not in payload:
                raise ValueError("No weights in update")
            weights = self.decrypt_weights(payload['weights'])
                
            # Validate weights structure
            if not self._validate_weights(weights):
                raise ValueError("Invalid weights structure")
                
            metrics = payload.get('metrics', {})
            current_round = payload.get('round', 0)
            local_epochs = payload.get('local_epochs', 1)
            
            # Calculate checksum for verification
            checksum = hashlib.sha256(pickle.dumps(weights)).hexdigest()
            if payload.get('checksum') and payload['checksum'] != checksum:
                raise ValueError("Weight checksum mismatch")
                
            # Store weights and update client state
            with self.clients_lock:
                self.client_weights.append({
                    'client_id': client_id,
                    'weights': weights,
                    'round': current_round,
                    'metrics': metrics,
                    'timestamp': time.time()
                })
                
                # Update client tracking info
                self.clients[client_id].update({
                    'updates_received': self.clients[client_id].get('updates_received', 0) + 1,
                    'last_update': time.time(),
                    'last_metrics': metrics,
                    'current_round': current_round,
                    'local_epochs': local_epochs,
                    'last_checksum': checksum
                })
                
            self.logger.info(f"Successfully processed weights from client {client_id} for round {current_round}")
            
            # Send acknowledgment with next steps
            response = {
                'type': MessageType.MODEL_UPDATE_ACK.value,
                'payload': {
                    'status': 'success',
                    'round': current_round,
                    'received_checksum': checksum,
                    'next_round': current_round + 1 if current_round < getattr(self.model, 'max_rounds', 50) else None,
                    'wait_for_aggregation': len(self.get_connected_clients()) > 1
                },
                'timestamp': time.time()
            }
            return True, response
                
        except ValueError as e:
            self.logger.warning(f"Validation error in model update from {client_id}: {str(e)}")
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {'error': str(e)},
                'timestamp': time.time()
            }
        except Exception as e:
            self.logger.error(f"Error processing model update from {client_id}: {str(e)}")
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {
                    'error': 'Internal error processing update',
                    'details': str(e)
                },
                'timestamp': time.time()
            }
    
    def _handle_disconnect(self, client_id: str, payload: Dict, client_socket: Optional[socket.socket] = None) -> Tuple[bool, Dict]:
        """Handle client disconnect."""
        with self.clients_lock:
            if client_id in self.clients:
                self.clients[client_id]['connected'] = False
        return True, {'status': 'disconnected'}
        
    def _handle_handshake_init(self, client_id: str, payload: Dict, client_socket: Optional[socket.socket] = None) -> Tuple[bool, Dict]:
        """
        Handle initial handshake with enhanced security and validation.
        """
        try:
            print(f"[HANDSHAKE] Processing init from {client_id}")
            
            # Validate payload
            if not isinstance(payload, dict):
                print("[HANDSHAKE ERROR] Invalid payload format")
                raise ValueError("Invalid handshake payload format")
            
            # Ensure we have the global server key
            global _server_key
            with _key_lock:
                if _server_key is None:
                    print("[HANDSHAKE] Initializing server key")
                    _server_key = Fernet.generate_key()
                    key_path = os.path.join(self.exp_dir, '.key')
                    with open(key_path, 'wb') as f:
                        f.write(_server_key)
                    os.chmod(key_path, 0o600)
                    
                self.key = _server_key
                print(f"[HANDSHAKE] Using server key with hash: {hashlib.sha256(self.key).hexdigest()[:8]}")
            
            # Extract client capabilities and version info
            client_version = payload.get('version', '1.0')
            client_capabilities = payload.get('capabilities', {})
            print(f"[HANDSHAKE] Client version: {client_version}")
            client_address = payload.get('address')
            
            if not client_address:
                if client_socket:
                    client_address = client_socket.getpeername()
                else:
                    raise ValueError("No client address provided")
                    
            # Generate new handshake credentials
            handshake_id = hashlib.sha256(os.urandom(32)).hexdigest()
            challenge = os.urandom(32).hex()
            handshake_timestamp = time.time()
            
            print(f"[HANDSHAKE] Generated credentials for {client_id}")
            print(f"[HANDSHAKE] Current key hash: {hashlib.sha256(self.key).hexdigest()[:8]}")
            
            # Store handshake state
            with self.clients_lock:
                client_state = {
                    'id': client_id,
                    'handshake_id': handshake_id,
                    'challenge': challenge,
                    'handshake_timestamp': handshake_timestamp,
                    'handshake_complete': False,
                    'key_hash': hashlib.sha256(self.key).hexdigest()[:8],
                    'connected': False,
                    'last_heartbeat': time.time(),
                    'address': client_address,
                    'version': client_version,
                    'capabilities': client_capabilities
                }
                
                if client_id in self.clients:
                    # Update existing client
                    if self.clients[client_id].get('connected', False):
                        self.logger.warning(f"Client {client_id} reinitializing while connected")
                    self.clients[client_id].update(client_state)
                else:
                    # New client registration
                    print(f"[HANDSHAKE] Registering new client: {client_id}")
                    self.clients[client_id] = client_state
                
                print(f"[HANDSHAKE] Ready to share key with client {client_id}")
                    
                # Prepare handshake response with challenge and key
            key_hash = hashlib.sha256(self.key).hexdigest()[:8]
            print(f"[HANDSHAKE] Sending server key with hash: {key_hash}")
            
            response = {
                'type': MessageType.HANDSHAKE_RESPONSE.value,
                'payload': {
                    'status': 'pending',
                    'handshake_id': handshake_id,
                    'challenge': challenge,
                    'server_time': datetime.now().isoformat(),
                    'server_version': '1.0',
                    'encryption_key': base64.b64encode(self.key).decode('utf-8'),
                    'key_hash': key_hash,
                    'protocol_version': '1.0',
                    'required_capabilities': {
                        'encryption': True,
                        'compression': True,
                        'chunked_transfer': True
                    }
                },
                'timestamp': handshake_timestamp
            }
            
            self.logger.info(f"[HANDSHAKE] Sending key with hash {key_hash} to client {client_id}")
            return True, response
            
        except ValueError as e:
            self.logger.warning(f"Handshake validation error for {client_id}: {str(e)}")
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {'error': str(e)},
                'timestamp': time.time()
            }
        except Exception as e:
            self.logger.error(f"Handshake error for {client_id}: {str(e)}")
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {'error': 'Internal handshake error'},
                'timestamp': time.time()
            }
    
    def _handle_handshake_response(self, client_id: str, payload: Dict, client_socket: Optional[socket.socket] = None) -> Tuple[bool, Dict]:
        """Handle handshake response with challenge verification."""
        try:
            # Get client ID from payload if not provided
            client_id = client_id or (payload.get('client_id') if isinstance(payload, dict) else None)
            if not client_id:
                error_msg = "No client ID provided"
                self.logger.error(f"Handshake failed: {error_msg}")
                error_response = {
                    'type': MessageType.ERROR.value,
                    'payload': {'error': error_msg},
                    'timestamp': time.time(),
                    'sequence': getattr(self, '_message_seq', 0) + 1
                }
                if client_socket:
                    self.send_message(client_socket, error_response)
                return False, error_response
            
            if not isinstance(payload, dict):
                error_msg = "Invalid handshake response format"
                self.logger.error(f"Handshake failed: {error_msg}")
                error_response = {
                    'type': MessageType.ERROR.value,
                    'payload': {'error': error_msg},
                    'timestamp': time.time(),
                    'sequence': getattr(self, '_message_seq', 0) + 1
                }
                if client_socket:
                    self.send_message(client_socket, error_response)
                return False, error_response
                
            # Initialize or get client state
            with self.clients_lock:
                # Initialize new client if needed
                if client_id not in self.clients:
                    self.clients[client_id] = {
                        'id': client_id,
                        'handshake_id': hashlib.sha256(os.urandom(32)).hexdigest(),
                        'handshake_complete': False,
                        'connected': False,
                        'last_heartbeat': time.time(),
                        'version': payload.get('version', '1.0'),
                        'metadata': payload.get('metadata', {}),
                        'key_hash': hashlib.sha256(self.key).hexdigest()[:8] if hasattr(self, 'key') else None
                    }
                
            # Verify client exists and is in handshake
            with self.clients_lock:
                if client_id not in self.clients:
                    raise ValueError("Unknown client")
                client = self.clients[client_id]
                
                if client.get('handshake_complete', False):
                    raise ValueError("Handshake already complete")
                    
                # Verify handshake ID
                if payload.get('handshake_id') != client['handshake_id']:
                    raise ValueError("Invalid handshake ID")
                    
                # Verify challenge response
                challenge = client.get('challenge')
                if not challenge or not self._verify_challenge_response(payload, challenge):
                    raise ValueError("Challenge verification failed")
                    
                # Generate session credentials
                session_id = hashlib.sha256(os.urandom(32)).hexdigest()
                session_key = os.urandom(32).hex()
                
                # Update client state
                client.update({
                    'session_id': session_id,
                    'session_key': session_key,
                    'handshake_complete': True,
                    # share the base64-style key (utf-8) so clients can initialize
                    'encryption_key': getattr(self, 'encryption_key', b'').decode('utf-8'),
                    'last_heartbeat': time.time(),
                    'connection_time': datetime.now().isoformat(),
                    'metadata': payload.get('metadata', {}),
                    'protocol_version': payload.get('protocol_version', '1.0')
                })
                
            # Send completion response
            response = {
                'type': MessageType.HANDSHAKE_COMPLETE.value,
                'payload': {
                    'status': 'success',
                    'client_id': client_id,
                    'session_id': session_id,
                    'session_key': session_key,
                    'server_time': datetime.now().isoformat(),
                    'server_version': '1.0',
                    'features_enabled': {
                        'encryption': True,
                        'compression': True,
                        'chunked_transfer': True
                    }
                },
                'timestamp': time.time()
            }
            
            # Log successful handshake
            self.logger.info(f"Completed handshake for client {client_id}")
            return True, response
            
        except ValueError as e:
            self.logger.warning(f"Handshake response error for {client_id}: {str(e)}")
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {'error': str(e)},
                'timestamp': time.time()
            }
        except Exception as e:
            self.logger.error(f"Error processing handshake response: {str(e)}")
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {'error': 'Internal handshake error'},
                'timestamp': time.time()
            }
        
    def _handle_handshake_complete(self, client_id: str, payload: Dict, client_socket: Optional[socket.socket] = None) -> Tuple[bool, Dict]:
        """Handle final handshake completion verification with session validation."""
        try:
            if not client_id:
                raise ValueError("No client ID provided")
                
            with self.clients_lock:
                if client_id not in self.clients:
                    raise ValueError("Unknown client")
                    
                client = self.clients[client_id]
                if not client.get('handshake_complete', False):
                    raise ValueError("Handshake not complete")
                    
                # Verify session
                session_id = payload.get('session_id')
                if not session_id or session_id != client.get('session_id'):
                    raise ValueError("Invalid session")
                    
                # Verify any final client capabilities
                client_features = payload.get('features_enabled', {})
                if not self._verify_client_capabilities(client_features):
                    raise ValueError("Missing required capabilities")
                    
                # Update client state for active session
                client.update({
                    'features': client_features,
                    'ready_for_training': True,
                    'last_activity': time.time()
                })
                
                # Send final confirmation
                response = {
                    'type': MessageType.HANDSHAKE_COMPLETE.value,
                    'payload': {
                        'status': 'success',
                        'client_id': client_id,
                        'session_id': session_id,
                        'ready_for_registration': True,
                        'server_config': {
                            'max_rounds': 50,
                            'batch_size': 32,
                            'learning_rate': 0.001,
                            'min_clients': 1
                        }
                    },
                    'timestamp': time.time()
                }
                
                self.logger.info(f"Client {client_id} fully initialized and ready")
                return True, response
                
        except ValueError as e:
            self.logger.warning(f"Handshake completion error for {client_id}: {str(e)}")
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {
                    'status': 'error',
                    'message': str(e)
                }
            }
        except Exception as e:
            self.logger.error(f"Error in handshake completion: {str(e)}")
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {
                    'status': 'error',
                    'message': 'Internal completion error'
                }
            }

    def _verify_challenge_response(self, payload: Dict, challenge: str) -> bool:
        """Verify client's response to handshake challenge."""
        try:
            response = payload.get('challenge_response')
            if not response:
                return False
                
            # Verify HMAC
            if 'hmac' in payload:
                key = base64.b64decode(payload['key'])
                msg = challenge.encode('utf-8')
                expected_hmac = hmac.new(key, msg, hashlib.sha256).hexdigest()
                return hmac.compare_digest(expected_hmac, payload['hmac'])
                
            # Verify basic challenge response
            expected = hashlib.sha256(challenge.encode('utf-8')).hexdigest()
            return hmac.compare_digest(expected, response)
            
        except Exception as e:
            self.logger.error(f"Challenge verification error: {str(e)}")
            return False
            
    def _verify_client_capabilities(self, features: Dict) -> bool:
        """Verify that client supports required features."""
        required = {
            'encryption': True,
            'compression': True,
            'chunked_transfer': True
        }
        
        return all(features.get(k) == v for k, v in required.items())
            
    def _validate_weights(self, weights) -> bool:
        """Validate model weights structure and values."""
        try:
            if not isinstance(weights, (list, tuple, dict)):
                return False
                
            # Basic structural validation
            if isinstance(weights, (list, tuple)):
                return all(isinstance(w, (list, tuple, dict)) or hasattr(w, '__iter__') for w in weights)
            elif isinstance(weights, dict):
                # Check if weights match model structure
                if hasattr(self.model, 'get_weights'):
                    model_weights = self.model.get_weights()
                    if len(weights) != len(model_weights):
                        return False
                return True
                
            return True
        except Exception as e:
            self.logger.error(f"Error validating weights: {str(e)}")
            return False
    
    def get_client_info(self, client_id: str) -> Optional[Dict[str, Any]]:
        """Get information about a specific client."""
        with self.clients_lock:
            return self.clients.get(client_id)
            
    def perform_handshake_server(self, client_socket: socket.socket) -> Tuple[bool, Optional[str]]:
        """
        Perform server-side handshake with a client.
        
        Args:
            client_socket: Connected client socket
            
        Returns:
            Tuple[bool, Optional[str]]: (success, client_id)
        """
        try:
            # Initialize sequence number for this handshake
            with self._seq_lock:
                self._message_seq = 0
                self._expected_seq = 1
                
            # Generate handshake init message
            init_msg = {
                'type': MessageType.HANDSHAKE_INIT.value,
                'payload': {
                    'server_time': datetime.now().isoformat(),
                    'version': '1.0',
                    'protocol_version': '1.0',
                    'required_capabilities': {
                        'encryption': True,
                        'compression': True,
                        'chunked_transfer': True
                    }
                },
                'timestamp': time.time(),
                'sequence': self._get_next_sequence()
            }
            
            # Send handshake init
            if not self.send_message(client_socket, init_msg):
                raise ConnectionError("Failed to send handshake init")
                
            # Wait for handshake response
            success, response = self.receive_message(client_socket)
            if not success or not response:
                raise ConnectionError("Failed to receive handshake response")
                
            if response.get('type') != MessageType.HANDSHAKE_RESPONSE.value:
                raise ValueError(f"Invalid response type: {response.get('type')}")
                
            # Extract client ID from response
            payload = response.get('payload', {})
            client_id = payload.get('client_id')
            if not client_id:
                raise ValueError("No client ID in handshake response")
                
            # Generate session token
            session_token = hashlib.sha256(f"{client_id}:{time.time()}".encode()).hexdigest()
            
            # Send handshake completion
            completion = {
                'type': MessageType.HANDSHAKE_COMPLETE.value,
                'payload': {
                    'status': 'success',
                    'client_id': client_id,
                    'session_token': session_token,
                    'server_time': datetime.now().isoformat(),
                    'server_version': '1.0',
                    'features_enabled': {
                        'encryption': True,
                        'compression': True,
                        'chunked_transfer': True
                    }
                },
                'timestamp': time.time(),
                'sequence': self._get_next_sequence()
            }
            
            if not self.send_message(client_socket, completion):
                raise ConnectionError("Failed to send handshake completion")
                
            return True, client_id
            
        except Exception as e:
            self.logger.error(f"Handshake failed: {str(e)}")
            return False, None
            return True, client_id
            
        except Exception as e:
            self.logger.error(f"Handshake failed: {str(e)}")
            return False, None
            
    def perform_handshake_client(self, client_socket: socket.socket) -> bool:
        """
        Perform client-side handshake with the server.
        
        Args:
            client_socket: Connected server socket
            
        Returns:
            bool: True if handshake successful
        """
        try:
            # Set timeout for receiving handshake init
            client_socket.settimeout(30)
            
            # Initialize sequence number for this handshake
            with self._seq_lock:
                self._message_seq = 0
                self._expected_seq = 1
            
            # Receive handshake init
            success, message = self.receive_message(client_socket)
            if not success or not message or message.get('type') != MessageType.HANDSHAKE_INIT.value:
                error_msg = "Invalid handshake init message"
                self.logger.error(error_msg)
                return False
                raise Exception(f"Invalid handshake init: {message.get('error', 'Unknown error')}")
            
            # Extract server info
            payload = message.get('payload', {})
            if not payload.get('version') or not payload.get('protocol_version'):
                raise Exception("Missing required server info in handshake init")
            
            # Send handshake response
            if not self.send_message(client_socket, {
                'type': MessageType.HANDSHAKE_RESPONSE.value,
                'payload': {
                    'client_id': f"client_{int(time.time())}",
                    'client_time': datetime.now().isoformat(),
                    'metadata': {}
                }
            }):
                raise Exception("Failed to send handshake response")
            
            # Receive handshake complete
            success, message = self.receive_message(client_socket)
            if not success or not message or message.get('type') != MessageType.HANDSHAKE_COMPLETE.value:
                raise Exception("Invalid handshake completion")
                
            # Store session token from server
            if message.get('payload', {}).get('session_token'):
                self.session_token = message['payload']['session_token']
            
            return True
            
        except Exception as e:
            self.logger.error(f"Handshake failed: {str(e)}")
            return False

    def _get_next_sequence(self) -> int:
        """Get the next message sequence number thread-safely."""
        with self._seq_lock:
            self._message_seq += 1
            return self._message_seq

    def cleanup(self):
        """Clean up resources when shutting down."""
        # Stop heartbeat manager
        if hasattr(self, 'heartbeat_manager'):
            self.heartbeat_manager.stop()
        
        # Clear client tracking
        with self.clients_lock:
            self.clients.clear()
            
        # Clear sessions
        with self.session_lock:
            self.client_sessions.clear()
            
        self.logger.info("Cleanup completed")
        return True