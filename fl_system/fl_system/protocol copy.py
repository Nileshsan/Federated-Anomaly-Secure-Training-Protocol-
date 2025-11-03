import socket
import json
import hashlib
import hmac
import os
import pickle
import base64
import time
import logging
from datetime import datetime, timedelta
from typing import Dict, List, Optional, Any, Tuple, Union
from threading import Lock
from enum import Enum
from cryptography.fernet import Fernet
from .heartbeat import HeartbeatManager

class MessageType(Enum):
    """Enumeration of message types for protocol communication."""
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
    """Handles communication protocol and client management for federated learning."""
    
    def __init__(self, model, exp_dir: str, logger: logging.Logger):
        """
        Initialize the protocol handler.
        
        Args:
            model: The federated learning model
            exp_dir: Path to experiment directory
            logger: Logger instance for recording events
        """
        self.model = model
        self.exp_dir = exp_dir
        self.logger = logger
        
        # Configure detailed logging
        self.logger.setLevel(logging.DEBUG)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - [%(threadName)s] %(message)s')
        
        # Add console handler for immediate feedback
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # Client management
        self.clients: Dict[str, Dict[str, Any]] = {}
        self.client_sessions: Dict[str, Dict[str, Any]] = {}
        self.session_lock = Lock()
        self.clients_lock = Lock()
        
        # Security
        self.key = Fernet.generate_key()
        self.cipher_suite = Fernet(self.key)
        
        # Connection settings
        self.message_timeout = 60  # seconds for normal messages
        self.last_cleanup = time.time()
        
        # Heartbeat management
        self.heartbeat_manager = HeartbeatManager(interval=5.0, timeout=30.0)
        self.heartbeat_timeout = float(self.heartbeat_manager.timeout)
        self._message_queue = []  # Queue for handling message order
        self._queue_lock = Lock()  # Lock for message queue
        
        # Start heartbeat manager with message queue awareness
        self.heartbeat_manager.set_message_queue(self._message_queue, self._queue_lock)
        self.heartbeat_manager.start()
        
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
                'training_config': client_info.get('training_config', {})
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
        
    def send_with_length(self, socket: socket.socket, data: bytes) -> bool:
        """Send data with length prefix."""
        try:
            length = len(data)
            length_bytes = length.to_bytes(4, byteorder='big')
            socket.sendall(length_bytes + data)
            return True
        except Exception as e:
            self.logger.error(f"Error sending data: {str(e)}")
            return False

    def receive_with_length(self, socket: socket.socket, timeout: float = 30) -> Optional[bytes]:
        """Receive data with length prefix."""
        try:
            socket.settimeout(timeout)
            
            # Receive length prefix
            length_bytes = b''
            while len(length_bytes) < 4:
                chunk = socket.recv(4 - len(length_bytes))
                if not chunk:
                    return None
                length_bytes += chunk
                
            message_length = int.from_bytes(length_bytes, byteorder='big')
            
            # Receive actual message
            message_bytes = b''
            while len(message_bytes) < message_length:
                remaining = message_length - len(message_bytes)
                chunk = socket.recv(min(8192, remaining))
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

    def send_message(self, socket: socket.socket, message: Union[Dict, str, MessageType], payload: Optional[Dict] = None) -> bool:
        """Send a message over the socket with support for chunked transfers.
        
        Args:
            socket: The socket to send over
            message: Either a complete message dict, or a message type (str or MessageType enum)
            payload: Optional payload when message is a type instead of complete dict
        """
        try:
            # Convert message to proper format if needed
            if isinstance(message, dict):
                msg_to_send = message
            elif isinstance(message, MessageType):
                msg_to_send = {
                    'type': message.value,
                    'payload': payload or {},
                    'timestamp': time.time()
                }
            elif isinstance(message, str):
                msg_to_send = {
                    'type': message,
                    'payload': payload or {},
                    'timestamp': time.time()
                }
            elif isinstance(message, tuple) and len(message) == 2:
                # Handle (success, response) tuple format
                msg_to_send = message[1] if isinstance(message[1], dict) else {
                    'type': str(message[0]),
                    'payload': message[1] if message[1] is not None else {},
                    'timestamp': time.time()
                }
            else:
                raise ValueError(f"Invalid message format: {type(message)}")

            # Validate payload size before serialization
            if 'payload' in msg_to_send and isinstance(msg_to_send['payload'], dict):
                # Check for large binary data in payload
                for key, value in msg_to_send['payload'].items():
                    if isinstance(value, bytes) and len(value) > 1024*1024:  # 1MB
                        # Convert large binary data to chunked format
                        chunks = []
                        chunk_size = 256 * 1024  # 256KB chunks
                        for i in range(0, len(value), chunk_size):
                            chunks.append(value[i:i + chunk_size])
                        msg_to_send['payload'][key] = {
                            '_chunked': True,
                            'total_size': len(value),
                            'chunk_size': chunk_size,
                            'num_chunks': len(chunks),
                            'chunks': chunks
                        }
            
            # Add checksum to message
            temp_serialized = json.dumps(msg_to_send, default=str).encode('utf-8')
            msg_to_send['checksum'] = hashlib.sha256(temp_serialized).hexdigest()
            
            # Final serialization with checksum
            serialized = json.dumps(msg_to_send, default=str).encode('utf-8')
            msg_size = len(serialized)
            
            # For large messages, use chunked transfer
            if msg_size > 10 * 1024 * 1024:  # 10MB threshold
                # Send transfer init message
                init_msg = {
                    'type': 'large_transfer_start',
                    'payload': {
                        'size': msg_size,
                        'msg_type': msg_to_send['type'],
                        'checksum': msg_to_send['checksum']
                    }
                }
                if not self.send_with_length(socket, json.dumps(init_msg).encode('utf-8')):
                    raise ConnectionError("Failed to send transfer init message")
                
                # Send chunks
                chunk_size = 256 * 1024  # 256KB chunks
                total_sent = 0
                chunk_number = 0
                
                while total_sent < msg_size:
                    chunk_start = total_sent
                    chunk_end = min(total_sent + chunk_size, msg_size)
                    chunk = serialized[chunk_start:chunk_end]
                    
                    chunk_msg = {
                        'type': 'message_chunk',
                        'payload': {
                            'chunk_index': chunk_number,
                            'data': base64.b64encode(chunk).decode('ascii')
                        }
                    }
                    
                    if not self.send_with_length(socket, json.dumps(chunk_msg).encode('utf-8')):
                        raise ConnectionError(f"Failed to send chunk {chunk_number}")
                    
                    total_sent += (chunk_end - chunk_start)
                    chunk_number += 1
                
                # Send completion message
                complete_msg = {
                    'type': 'transfer_complete',
                    'payload': {'checksum': msg_to_send['checksum']}
                }
                return self.send_with_length(socket, json.dumps(complete_msg).encode('utf-8'))
            
            # For small messages, send directly
            return self.send_with_length(socket, serialized)
            
        except Exception as e:
            self.logger.error(f"Error serializing/sending message: {str(e)}")
            return False

    def receive_message(self, socket: socket.socket, timeout: float = 30) -> Optional[Dict]:
        """Receive a message from the socket with support for chunked transfers.
        
        Args:
            socket: The socket to receive from
            timeout: Timeout in seconds
            
        Returns:
            The parsed message as a dict, or None if an error occurred
        """
        try:
            data = self.receive_with_length(socket, timeout)
            if not data:
                return None
                
            message = json.loads(data.decode('utf-8'))
            
            # Handle chunked transfer
            if message.get('type') == 'large_transfer_start':
                transfer_info = message['payload']
                total_size = transfer_info['size']
                msg_type = transfer_info['msg_type']
                expected_checksum = transfer_info.get('checksum')
                
                # Prepare to receive chunks
                chunks = []
                total_received = 0
                
                while total_received < total_size:
                    chunk_data = self.receive_with_length(socket, timeout)
                    if not chunk_data:
                        raise ConnectionError("Connection closed during chunked transfer")
                        
                    chunk_msg = json.loads(chunk_data.decode('utf-8'))
                    if chunk_msg['type'] != 'message_chunk':
                        raise ValueError(f"Expected message_chunk, got {chunk_msg['type']}")
                        
                    chunk = base64.b64decode(chunk_msg['payload']['data'])
                    chunks.append(chunk)
                    total_received += len(chunk)
                
                # Wait for completion message
                complete_data = self.receive_with_length(socket, timeout)
                if not complete_data:
                    raise ConnectionError("Did not receive transfer completion message")
                    
                complete_msg = json.loads(complete_data.decode('utf-8'))
                if complete_msg['type'] != 'transfer_complete':
                    raise ValueError(f"Expected transfer_complete, got {complete_msg['type']}")
                
                # Combine chunks and verify
                full_data = b''.join(chunks)
                if len(full_data) != total_size:
                    raise ValueError(f"Transfer size mismatch: {len(full_data)} != {total_size}")
                
                # Parse the reassembled message
                message = json.loads(full_data.decode('utf-8'))
                if message.get('checksum') != expected_checksum:
                    raise ValueError("Checksum mismatch in reassembled message")
                
            return message
        except Exception as e:
            self.logger.error(f"Error receiving/deserializing message: {str(e)}")
            return None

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
            
    def _handle_register(self, client_id: str, payload: Dict, client_socket: Optional[socket.socket] = None) -> Tuple[bool, Dict]:
        """Handle client registration."""
        self.logger.info(f"Processing registration from {client_id}")
        
        # Extract client info from payload
        if not isinstance(payload, dict):
            self.logger.error(f"Invalid registration payload from {client_id}")
            return False, {
                'type': MessageType.ERROR.value,
                'payload': {'error': 'Invalid registration format'},
                'timestamp': time.time()
            }
        
        # Log the received payload for debugging
        self.logger.debug(f"Registration payload from {client_id}: {payload}")
        
        # Extract session_id and validate
        session_id = payload.get('session_id')
        with self.clients_lock:
            if client_id not in self.clients or self.clients[client_id].get('session_id') != session_id:
                self.logger.error(f"Invalid session for client {client_id}")
                return False, {
                    'type': MessageType.ERROR.value,
                    'payload': {'error': 'Invalid session'},
                    'timestamp': time.time()
                }
        
        # Register the client
        client_info = {
            'address': payload.get('address'),
            'metadata': payload.get('metadata', {}),
            'session_id': session_id,
            'version': payload.get('version')
        }
        success = self.register_client(client_id, client_info)
        
        if success:
            # Send registration response
            response = {
                'type': 'register_response',
                'status': 'success',
                'config': {
                    'client_id': client_id,
                    'max_rounds': self.model.max_rounds if hasattr(self.model, 'max_rounds') else 50,
                    'local_epochs': 1,  # Reduced to 1 epoch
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
                },
                'timestamp': time.time()
            }
            return True, response
            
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
                        'features': self.model.input_dim,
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
        """Handle model update from client with enhanced validation and chunked transfer support."""
        try:
            # Validate client and payload
            with self.clients_lock:
                if client_id not in self.clients:
                    raise ValueError("Client not registered")
                if not self.clients[client_id]['handshake_complete']:
                    raise ValueError("Client handshake incomplete")
                
            if not isinstance(payload, dict):
                raise ValueError("Invalid payload format")
                
            # Handle chunked updates if present
            if '_chunked' in payload:
                weights = self._reassemble_chunked_update(payload, client_id)
            else:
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
                if not hasattr(self, 'client_weights'):
                    self.client_weights = []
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
                    'next_round': current_round + 1 if current_round < self.model.max_rounds else None,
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
        
        The handshake process:
        1. Client sends init request with capabilities
        2. Server generates handshake ID and challenge
        3. Client must respond with signed challenge
        4. Server verifies and completes handshake
        """
        try:
            # Validate payload
            if not isinstance(payload, dict):
                raise ValueError("Invalid handshake payload format")
                
            # Extract client capabilities and version info
            client_version = payload.get('version', '1.0')
            client_capabilities = payload.get('capabilities', {})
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
            
            # Store handshake state
            with self.clients_lock:
                client_state = {
                    'id': client_id,
                    'handshake_id': handshake_id,
                    'challenge': challenge,
                    'handshake_timestamp': handshake_timestamp,
                    'handshake_complete': False,
                    'connected': False,
                    'last_heartbeat': time.time(),
                    'address': client_address,
                    'version': client_version,
                    'capabilities': client_capabilities
                }
                
                if client_id in self.clients:
                    # Update existing client
                    if self.clients[client_id]['connected']:
                        self.logger.warning(f"Client {client_id} reinitializing while connected")
                    self.clients[client_id].update(client_state)
                else:
                    # New client registration
                    self.clients[client_id] = client_state
                    
            # Prepare handshake response with challenge
            response = {
                'type': MessageType.HANDSHAKE_RESPONSE.value,
                'payload': {
                    'status': 'pending',
                    'handshake_id': handshake_id,
                    'challenge': challenge,
                    'server_time': datetime.now().isoformat(),
                    'server_version': '1.0',
                    'protocol_version': '1.0',
                    'required_capabilities': {
                        'encryption': True,
                        'compression': True,
                        'chunked_transfer': True
                    }
                },
                'timestamp': handshake_timestamp
            }
            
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
                raise ValueError("No client ID provided")
            
            if not isinstance(payload, dict):
                raise ValueError("Invalid handshake response format")
                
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
                        'metadata': payload.get('metadata', {})
                    }
                
            # Verify client exists and is in handshake
            with self.clients_lock:
                if client_id not in self.clients:
                    raise ValueError("Unknown client")
                client = self.clients[client_id]
                
                if client['handshake_complete']:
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
                    'connected': True,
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
                if not client['handshake_complete']:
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
                            'min_clients': 2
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
                return all(isinstance(w, (list, tuple, dict)) for w in weights)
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
            
    def _reassemble_chunked_update(self, payload: Dict, client_id: str) -> Any:
        """Reassemble a chunked model update."""
        try:
            chunk_info = payload['_chunked']
            if not isinstance(chunk_info, dict):
                raise ValueError("Invalid chunk info format")
                
            total_size = chunk_info['total_size']
            num_chunks = chunk_info['num_chunks']
            chunks = chunk_info.get('chunks', [])
            
            if not chunks or len(chunks) != num_chunks:
                raise ValueError(f"Missing chunks: got {len(chunks)}, expected {num_chunks}")
                
            # Reassemble chunks
            reassembled = b''
            for chunk in chunks:
                if isinstance(chunk, str):
                    chunk = base64.b64decode(chunk)
                reassembled += chunk
                
            if len(reassembled) != total_size:
                raise ValueError(f"Size mismatch: got {len(reassembled)}, expected {total_size}")
                
            # Decrypt and deserialize
            return self.decrypt_weights(reassembled)
            
        except Exception as e:
            self.logger.error(f"Error reassembling chunked update from {client_id}: {str(e)}")
            raise
        """Get information about a specific client."""
        with self.clients_lock:
            return self.clients.get(client_id)
            
    def receive_message(self, client_socket: socket.socket) -> Tuple[bool, Dict]:
        """
        Receive and parse a message from a client socket.
        
        Args:
            client_socket: Connected client socket
            
        Returns:
            Tuple of (success, message_dict)
        """
        try:
            # Receive message length first (4 bytes)
            length_data = client_socket.recv(4)
            if not length_data:
                return False, {'error': 'Connection closed'}
                
            message_length = int.from_bytes(length_data, byteorder='big')
            
            # Receive the actual message
            message_data = b""
            while len(message_data) < message_length:
                chunk = client_socket.recv(min(4096, message_length - len(message_data)))
                if not chunk:
                    return False, {'error': 'Connection closed during message receipt'}
                message_data += chunk

            # Debug: log the length and preview of received bytes (also print to console)
            try:
                preview = message_data[:200]
                self.logger.debug(f"Received message length={message_length}, preview={preview!r}")
                try:
                    print(f"[PROTO RECV] length={message_length} preview={preview!r}")
                except Exception:
                    print(f"[PROTO RECV] length={message_length} (preview unavailable)")
            except Exception:
                self.logger.debug("Received message (preview unavailable)")
                print("[PROTO RECV] preview unavailable")
            
            # Parse message without encryption first
            try:
                message = json.loads(message_data.decode())
                if not isinstance(message, dict):
                    return False, {'error': 'Invalid message format'}
                return True, message
            except json.JSONDecodeError:
                # Try decryption if JSON parsing fails
                try:
                    decrypted = self.cipher_suite.decrypt(message_data)
                    message = json.loads(decrypted.decode())
                    if not isinstance(message, dict):
                        return False, {'error': 'Invalid message format'}
                    return True, message
                except Exception as e:
                    self.logger.exception("Message decryption/parsing failed")
                    try:
                        import traceback
                        traceback.print_exc()
                    except Exception:
                        pass
                    return False, {'error': f'Message decryption/parsing failed: {str(e)}'}
                    
            # Validate message structure
            if not isinstance(message, dict):
                return False, {'error': 'Invalid message format'}
            
            if 'type' not in message or 'payload' not in message:
                return False, {'error': 'Missing required message fields'}
            
            return True, message
            
        except Exception as e:
            self.logger.error(f"Error receiving message: {str(e)}")
            return False, {'error': str(e)}
            
    def send_message(self, client_socket: socket.socket, message_type_or_message, payload: Optional[Dict] = None) -> bool:
        """
        Send a message to a client socket.

        This helper accepts either:
        - (client_socket, message_dict) where message_dict is the full message to send
        - (client_socket, message_type, payload) where message_type is a MessageType or string

        Messages are sent as a 4-byte big-endian length prefix followed by UTF-8 JSON.
        """
        try:
            # Build message depending on args
            if isinstance(message_type_or_message, dict):
                message = message_type_or_message
            else:
                msg_type = message_type_or_message.value if isinstance(message_type_or_message, MessageType) else message_type_or_message
                message = {
                    'type': msg_type,
                    'payload': payload or {},
                    'timestamp': time.time()
                }

            # Ensure it's JSON serializable
            try:
                serialized = json.dumps(message, default=str).encode('utf-8')
            except Exception as e:
                self.logger.error(f"Message serialization failed: {str(e)}")
                return False

            # Debug: log length and preview (also print to console)
            try:
                preview = serialized[:200]
                self.logger.debug(f"Sending message length={len(serialized)}, preview={preview!r}")
                try:
                    print(f"[PROTO SEND] length={len(serialized)} preview={preview!r}")
                except Exception:
                    print(f"[PROTO SEND] length={len(serialized)} (preview unavailable)")
            except Exception:
                self.logger.debug("Sending message (preview unavailable)")
                print("[PROTO SEND] preview unavailable")

            # Send length prefix + message atomically
            try:
                length_bytes = len(serialized).to_bytes(4, byteorder='big')
                client_socket.sendall(length_bytes + serialized)
                return True
            except Exception as e:
                self.logger.exception("Failed to send message")
                try:
                    import traceback
                    traceback.print_exc()
                except Exception:
                    pass
                print(f"[PROTO SEND ERROR] {str(e)}")
                return False

        except Exception as e:
            self.logger.error(f"Error in send_message: {str(e)}")
            return False
            
    def perform_handshake_server(self, client_socket: socket.socket) -> Tuple[bool, Optional[str]]:
        """
        Perform server-side handshake with a client.
        
        Args:
            client_socket: Connected client socket
            
        Returns:
            Tuple of (success, client_id)
        """
        try:
            # Send handshake init
            if not self.send_message(client_socket, MessageType.HANDSHAKE_INIT, {
                'server_time': datetime.now().isoformat(),
                'version': '1.0',
                'protocol_version': '1.0'
            }):
                raise Exception("Failed to send handshake request")
            
            # Receive handshake response with timeout
            client_socket.settimeout(30)
            success, message = self.receive_message(client_socket)
            if not success or not message or message.get('type') != MessageType.HANDSHAKE_RESPONSE.value:
                raise Exception(f"Invalid handshake response: {message.get('error', 'Unknown error')}")
            
            # Extract client info (client may optionally provide an id)
            payload = message.get('payload', {})
            client_id = payload.get('client_id') if isinstance(payload, dict) else None

            # Do NOT register the client here. The server assigns the authoritative client_id
            # during the registration phase. Return any client-sent id for informational purposes.

            # Send handshake complete with session token
            session_token = hashlib.sha256(str(time.time()).encode()).hexdigest()
            if not self.send_message(client_socket, MessageType.HANDSHAKE_COMPLETE, {
                'status': 'success',
                'client_id': client_id,
                'session_token': session_token
            }):
                raise Exception("Failed to send handshake completion")
                
            # Store session token
            with self.session_lock:
                if client_id:
                    self.client_sessions[client_id] = {
                        'token': session_token,
                        'timestamp': time.time()
                    }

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
            
            # Receive handshake init
            success, message = self.receive_message(client_socket)
            if not success or not message or message.get('type') != MessageType.HANDSHAKE_INIT.value:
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

    def cleanup(self):
        """Clean up resources when shutting down."""
        # Stop heartbeat manager
        if hasattr(self, 'heartbeat_manager'):
            self.heartbeat_manager.stop()
        
        # Clear client tracking
        with self.clients_lock:
            self.clients.clear()