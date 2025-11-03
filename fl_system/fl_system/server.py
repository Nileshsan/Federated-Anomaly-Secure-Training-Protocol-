from .model import FederatedAutoencoder
from .protocol import ProtocolHandler, MessageType
from typing import List, Dict, Any
import socket
import threading
import logging
import time
import os
from datetime import datetime

class FederatedServer:
    def __init__(self, host='localhost', port=5000):
        self.host = host
        self.port = port
        self.clients = []
        self.client_weights = []
        self.model = None
        self.running = False
        self.server_socket = None
        self.current_round = 0
        self.max_rounds = 10
        self.round_lock = threading.Lock()
        self.logger = self._setup_logger()
        
        # Initialize protocol handler
        self.protocol_handler = None  # Will be initialized after model is created

    def _setup_logger(self) -> logging.Logger:
        """Setup logger for the federated server."""
        logger = logging.getLogger('FederatedServer')
        logger.setLevel(logging.INFO)
        
        # Create console handler if none exists
        if not logger.handlers:
            handler = logging.StreamHandler()
            formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
            handler.setFormatter(formatter)
            logger.addHandler(handler)
            
        return logger
        
    def initialize_model(self, input_dim=123):  # Update to match your data dimension
        """Initialize the global model."""
        self.model = FederatedAutoencoder(input_dim=input_dim)
        self.logger.info(f"Global model initialized with input_dim={input_dim}")
        
        # Initialize protocol handler after model is created
        import os
        exp_dir = os.path.join('experiments', f'experiment_{time.strftime("%Y%m%d_%H%M%S")}')
        os.makedirs(exp_dir, exist_ok=True)
        self.protocol_handler = ProtocolHandler(self.model, exp_dir, self.logger)
        
    def start(self):
        """Start the federated learning server."""
        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(5)
        self.running = True
        self.logger.info(f"Server started on {self.host}:{self.port}")
        
        # Initialize model with correct dimensions
        self.initialize_model(input_dim=123)  # Update this to match your data dimension
        
    def handle_client(self, client_socket, address):
        """Handle client connection with enhanced error handling and client state tracking."""
        client_id = None
        try:
            # Set socket options for better performance
            client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            client_socket.settimeout(30)  # 30 second initial timeout
            
            # Send initial handshake
            init_message = {
                'type': MessageType.HANDSHAKE_INIT.value,
                'payload': {
                    'server_time': datetime.now().isoformat(),
                    'version': '1.0',
                    'protocol_version': '1.0'
                },
                'timestamp': time.time()
            }
            if not self.protocol_handler.send_message(client_socket, init_message):
                self.logger.error("Failed to send initial handshake")
                return
                
            while self.running:
                # Receive message from client using protocol handler
                message = self.protocol_handler.receive_message(client_socket)
                if not message:  # Connection closed or error
                    if client_id:
                        self.logger.info(f"Client {client_id} disconnected")
                    else:
                        self.logger.debug(f"Connection from {address} closed")
                    break
                    
                # Get message type and client id
                if isinstance(message, tuple):
                    success, msg = message
                    if not success:
                        self.logger.warning(f"Message error: {msg}")
                        continue
                    message = msg
                    
                message_type = message.get('type')
                if not message_type:
                    self.logger.warning("Message missing type field")
                    continue
                    
                # Get or update client_id
                payload = message.get('payload', {})
                new_client_id = payload.get('client_id') if isinstance(payload, dict) else None
                if new_client_id:
                    client_id = new_client_id
                    
                # Handle message
                try:
                    success, response = self.protocol_handler.handle_message(
                        client_id or str(address), 
                        message_type,
                        payload,
                        client_socket
                    )
                    
                    # Send response if needed
                    if response:
                        if not self.protocol_handler.send_message(client_socket, response):
                            self.logger.error(f"Failed to send response to {client_id or address}")
                            break
                except Exception as e:
                    self.logger.error(f"Error handling message from {client_id or address}: {str(e)}")
                    response = {
                        'type': MessageType.ERROR.value,
                        'payload': {'error': str(e)},
                        'timestamp': time.time()
                    }
                    self.protocol_handler.send_message(client_socket, response)
                    
            # Cleanup client state
            if client_id:
                try:
                    _, _ = self.protocol_handler.handle_message(
                        client_id,
                        MessageType.DISCONNECT.value,
                        {'reason': 'connection_closed'},
                        None
                    )
                except Exception as e:
                    self.logger.error(f"Error cleaning up client {client_id}: {str(e)}")
                    
        except Exception as e:
            self.logger.error(f"Error in client handler for {client_id or address}: {str(e)}")
        finally:
            try:
                client_socket.close()
            except Exception as e:
                self.logger.error(f"Error closing socket: {str(e)}")
                pass  # Continue with cleanup
                # Additional error handling
                if not success:
                    if isinstance(response, dict):
                        self.logger.error(f"Message handler failed: {response.get('error', 'unknown error')}")
                    else:
                        self.logger.error(f"Message handler failed: {str(response)}")
                else:
                    self.logger.debug(f"Successfully handled message type {message_type}")
                    
            except Exception as e:
                self.logger.error(f"Error in client handler: {str(e)}")
            finally:
                try:
                    client_socket.close()
                    self.logger.debug(f"Closed connection from {address}")
                except Exception as e:
                    self.logger.error(f"Error closing client socket: {str(e)}")