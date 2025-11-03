import os
import sys
import tkinter as tk
from tkinter import ttk, messagebox
import pickle
import socket
import threading
import json
import numpy as np
import time
import hashlib
from datetime import datetime
from enum import Enum
import psutil
import copy
from concurrent.futures import ThreadPoolExecutor, TimeoutError
from .server_state import ServerState

# Set up import paths
fl_system_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if fl_system_path not in sys.path:
    sys.path.insert(0, fl_system_path)

# Import utilities and setup
from fl_system.utils import (
    setup_tensorflow,
    setup_logging,
    Timer,
    ExperimentTracker,
    create_experiment_dir,
    SecureSerializer,
    ClientAuthenticator,
    secure_serialization,
    authentication
)

from fl_system.model import FederatedAutoencoder
from fl_system.aggregation import FederatedAggregator
from fl_system.protocol import ProtocolHandler, MessageType

# Initialize TensorFlow configuration first
setup_tensorflow()

# Initialize logging
logger = setup_logging('fl_server', 'server.log')

# Default server configuration
DEFAULT_SERVER_CONFIG = {
    'host': 'localhost',
    'port': 5000,
    'exp_base': os.path.join(fl_system_path, 'experiments'),
    'max_clients': 100,
    'socket_timeout': 30,
    'heartbeat_interval': 30,
    'training': {
        'local_epochs': 1,
        'batch_size': 32,
        'max_rounds': 50,
    },
    'chunk_size': 8 * 1024 * 1024,  # 8MB default chunk size
    'buffer_size': 8 * 1024 * 1024,  # 8MB default buffer size
    'max_retries': 3,
    'retry_delay': 1.0,
    'handshake_timeout': 10,
    'client_timeout': 60,
    'max_message_size': 100 * 1024 * 1024,  # 100MB max message size
    'reconnect_timeout': 30,
    'max_reconnect_attempts': 5,
    'backoff_factor': 2.0,
    'transfer_timeout': 300,  # 5 minutes
    'keepalive_interval': 10,
    'keepalive_retries': 5
}

# Import message types from protocol
from fl_system.protocol import MessageType  # Use centralized message types

class FLServer:
    """Enhanced Federated Learning Server with robust connection handling."""
    
    def __init__(self, host='localhost', port=5000):
        """Initialize the FLServer with default configuration."""
        # Copy the default config
        self.SERVER_CONFIG = copy.deepcopy(DEFAULT_SERVER_CONFIG)
        self.SERVER_CONFIG.update({
            'host': host,
            'port': port
        })
        
        # Initialize thread synchronization objects
        self._config_lock = threading.Lock()  # For config access
        self.client_lock = threading.Lock()   # For client state
        self.socket_lock = threading.Lock()   # For socket operations
        self.model_lock = threading.Lock()    # For model updates
        self.server_lock = threading.Lock()   # For server state management
        self.session_lock = threading.Lock()  # For session management
        
        # Initialize other attributes
        self._server_config = copy.deepcopy(self.SERVER_CONFIG)
        
        # Server state
        self.server_socket = None
        self.server_state = ServerState()
        self.server_thread = None
        self._stop_flag = threading.Event()
        self.running = False
        self.clients = {}
        self.client_locks = {}
        self.client_protocols = {}  # Per-client protocol handlers
        self.client_sockets = {}    # Client sockets
        self.model_chunks = {}      # Track model chunks
        
        # Model and protocol state
        self.model = None
        self.protocol_handler = None
        self.logger = logger
        
        # Thread pool for handling client connections
        self.thread_pool = ThreadPoolExecutor(max_workers=10)
        
    def configure_socket(self):
        """Configure server socket with optimized settings."""
        try:
            self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            
            # Enable address reuse
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            
            # Increase buffer sizes
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4*1024*1024)
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4*1024*1024)
            
            # Configure keepalive
            self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            
            # Platform-specific optimizations
            if hasattr(socket, 'TCP_KEEPIDLE'):
                self.server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60)
            if hasattr(socket, 'TCP_KEEPINTVL'):
                self.server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
            if hasattr(socket, 'TCP_KEEPCNT'):
                self.server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5)
                
            self.logger.info("Server socket configured with optimized settings")
            
        except Exception as e:
            self.logger.error(f"Error configuring socket: {str(e)}")
            raise
            
    def run_server(self):
        """Run the server in a separate thread."""
        if self.server_thread and self.server_thread.is_alive():
            self.logger.warning("Server already running")
            return
            
        # Clear stop flag and set running state
        self._stop_flag.clear()
        self.server_state.start()
        
        def server_loop():
            """Main server loop."""
            try:
                # Configure and bind socket
                self.configure_socket()
                self.server_socket.bind((self.SERVER_CONFIG['host'], self.SERVER_CONFIG['port']))
                self.server_socket.listen(self.SERVER_CONFIG['max_clients'])
                
                # Store socket in server state
                self.server_state.set_socket(self.server_socket)
                
                self.logger.info(f"Server started on {self.SERVER_CONFIG['host']}:{self.SERVER_CONFIG['port']}")
                
                while self.server_state.is_running and not self._stop_flag.is_set():
                    try:
                        # Set a timeout so we can check stop flag
                        self.server_socket.settimeout(1.0)
                        try:
                            client_socket, address = self.server_socket.accept()
                            self.logger.info(f"New connection from {address}")
                            
                            # Handle client in thread pool
                            self.thread_pool.submit(self.handle_client_connection, client_socket, address)
                        except socket.timeout:
                            continue
                        except Exception as e:
                            if not self._stop_flag.is_set():
                                self.logger.error(f"Error accepting connection: {str(e)}")
                                
                    except Exception as e:
                        if not self._stop_flag.is_set():
                            self.logger.error(f"Error in server loop: {str(e)}")
                        break
                        
                    time.sleep(0.1)  # Small delay to prevent tight loop
                    
            except Exception as e:
                self.logger.error(f"Server error: {str(e)}")
            finally:
                self.cleanup()
                
        # Start server loop in thread
        self.server_thread = threading.Thread(target=server_loop, name="ServerThread", daemon=False)
        self.server_thread.start()
        
        self.logger.info("Server thread started")

    def stop_server(self):
        """Stop the server gracefully with enhanced cleanup and error handling."""
        with self.session_lock:
            if not self.server_running:
                logger.warning("Server is not running")
                return

            try:
                logger.info("Initiating server shutdown sequence...")
                self._stop_flag.set()

                # Stop server state and close socket with timeout
                timeout = 10  # seconds
                stop_success = False
                try:
                    with concurrent.futures.ThreadPoolExecutor() as executor:
                        future = executor.submit(self.server_state.stop)
                        stop_success = future.result(timeout=timeout)
                except concurrent.futures.TimeoutError:
                    logger.error(f"Server state stop operation timed out after {timeout} seconds")
                except Exception as e:
                    logger.error(f"Error stopping server state: {e}", exc_info=True)

                # Force close socket if graceful stop failed
                try:
                    self.server_state.close_socket()
                    logger.info("Server socket closed successfully")
                except Exception as e:
                    logger.error(f"Error closing server socket: {e}", exc_info=True)

                # Wait for server thread to finish with timeout
                if self.server_thread and self.server_thread.is_alive():
                    try:
                        self.server_thread.join(timeout=5.0)
                        if self.server_thread.is_alive():
                            self.logger.warning("Server thread did not stop gracefully")
                    except Exception as e:
                        logger.error(f"Error waiting for server thread to finish: {e}", exc_info=True)
                
                # Cleanup resources
                try:
                    self.cleanup()
                    self.logger.info("Server stopped successfully")
                except Exception as e:
                    logger.error(f"Error during final cleanup: {e}", exc_info=True)
                    raise  # Re-raise the exception to notify caller
                    
            except Exception as e:
                self.logger.error(f"Error stopping server: {str(e)}")
                raise
            finally:
                # Ensure server state is properly reset
                self.server_running = False
                self.server_thread = None

    def cleanup(self):
        """Clean up server resources."""
        try:
            # Set stop flag first to prevent new connections
            self._stop_flag.set()
            
            # Close all client connections with proper cleanup
            with self.client_lock:
                for client_id, socket in list(self.client_sockets.items()):
                    try:
                        # Try to send disconnect message
                        try:
                            self._send_with_timeout(socket, {
                                "type": "disconnect",
                                "payload": {"reason": "server_shutdown"}
                            })
                        except:
                            pass
                            
                        # Proper socket shutdown sequence
                        try:
                            socket.shutdown(socket.SHUT_RDWR)
                        except:
                            pass
                            
                        try:
                            socket.close()
                        except:
                            pass
                            
                        self.logger.info(f"Closed connection for client {client_id}")
                    except Exception as e:
                        self.logger.warning(f"Error closing client socket {client_id}: {e}")
                
                # Clear all client data structures
                self.clients.clear()
                self.client_sockets.clear()
                self.client_protocols.clear()
                self.model_chunks.clear()
            
            # Clean shutdown of thread pool
            try:
                self.thread_pool.shutdown(wait=True)  # Wait for threads to finish
            except:
                pass
                
            self.logger.info("Cleanup completed")
            
        except Exception as e:
            self.logger.error(f"Error during cleanup: {str(e)}")
            
    def send_error_response(self, socket, error_message: str, error_code: str = 'UNKNOWN_ERROR', **additional_data):
        """Send a standardized error response to client with enhanced reliability."""
        try:
            # Validate socket is still connected
            try:
                socket.getpeername()
            except Exception:
                logger.error("Cannot send error - socket disconnected")
                return False
                
            error_response = {
                'type': MessageType.ERROR.value,
                'payload': {
                    'error_code': error_code,
                    'message': error_message,
                    'timestamp': time.time(),
                    **additional_data
                }
            }
            
            # Ensure error code is standardized
            if not error_code:
                error_code = 'UNKNOWN_ERROR'
            if not isinstance(error_code, str):
                error_code = str(error_code)
                
            sent_ok = False
            with self.socket_lock:
                sent_ok = self._send_with_retry(socket, error_response, timeout=30)
                
            if sent_ok:
                logger.error(f"Sent error to client: [{error_code}] {error_message}")
                return True
            else:
                logger.error(f"Failed to send error to client: [{error_code}] {error_message}")
                return False
                
        except Exception as e:
            logger.error(f"Failed to send error response: {str(e)}")
            if not error_message:
                error_message = 'Unknown error occurred'
            if not error_code:
                error_code = 'UNKNOWN_ERROR'
            return False

# Server configuration
SERVER_CONFIG = {
    'host': 'localhost',
    'port': 5000,
    'max_clients': 10,
    'heartbeat_interval': 5,  # seconds
    'chunk_size': 8388608,  # 8MB chunk size for transfers
    'socket_timeout': { 
        'default': 30,
        'registration': 30,
        'transfer': 300,
        'heartbeat': 5
    },
    'retry': {
        'max_attempts': 3,
        'initial_delay': 1.0,
        'max_delay': 5.0
    }
}

# Training configuration
TRAINING_CONFIG = {
    'min_clients': 1,  # Minimum number of clients required for training
    'rounds': 50,      # Number of training rounds
    'epochs': 1,       # Local epochs per round
    'batch_size': 32,
    'learning_rate': 0.001,
    'optimizer_config': {
        'type': 'adam',
        'params': {
            'beta_1': 0.9,
            'beta_2': 0.999
        }
    }
}


class ServerGUI:
    def __init__(self, root):
        """Initialize the Server GUI with all required components and locks.
        
        Args:
            root: The Tkinter root window for the application
        """
        # Store root window
        self.root = root
        
        # Initialize all locks first
        self._config_lock = threading.Lock()  # For config access
        self.client_lock = threading.Lock()   # For client state
        self.socket_lock = threading.Lock()   # For socket operations
        self.model_lock = threading.Lock()    # For model updates
        self.session_lock = threading.Lock()  # For session management
        self.buffer_lock = threading.Lock()   # For buffer operations
        self.model_update_lock = threading.Lock()  # For model updates
        
        # Initialize state flags
        self.server_running = False   # Server operational status
        self.training_active = False  # Training status
        self.current_round = 0       # Current training round
        self._stop_flag = threading.Event()  # For graceful shutdown
        
        # Initialize model and handler references
        self.model = None            # Will be initialized when starting server
        self.protocol_handler = None # Protocol handler instance
        self.clean_handler = None    # Cleanup handler
        
        # Initialize tracking dictionaries
        self.clients = {}            # Active clients
        self.client_weights = {}     # Client weight tracking
        self.client_protocols = {}   # Client protocol handlers
        self.client_sockets = {}     # Client socket connections
        self.client_locks = {}       # Individual client locks
        self.transfer_locks = {}     # For tracking ongoing transfers
        self.model_chunks = {}       # Model chunk tracking
        self.connection_states = {}  # Connection state tracking
        
        # Initialize server components
        self.server_socket = None   # Main server socket
        self.server_thread = None   # Main server thread
        self.monitor_thread = None  # Connection monitor thread
        
        # Store root window
        self.root = root
        
        # Initialize threading components first
        self._config_lock = threading.Lock()
        self.server_lock = threading.Lock()
        self.client_lock = threading.Lock()  # Main lock for client state management
        self.session_lock = threading.Lock()  # For session management
        self.model_lock = threading.Lock()   # For model updates
        
        # Initialize thread-safe state variables
        self.server_running = False  # Flag to control server operation
        self._stop_flag = threading.Event()  # For graceful shutdown
        self.model = None  # Will be initialized when starting server
        
        # Initialize handlers and states
        self.clean_handler = CleanHandler(self)
        self.client_locks = {}  # Individual client locks
        self.transfer_locks = {}  # For tracking ongoing transfers
        self.model_update_lock = threading.Lock()
        self.buffer_lock = threading.Lock()
        
        # Initialize connection states and tracking
        self.connection_states = {}
        self.clients = {}  # Active clients
        self.client_sockets = {}  # Client socket connections
        self.client_weights = {}  # Client weight tracking
        self.client_protocols = {}  # Client protocol handlers
        self.model_chunks = {}  # Model chunk tracking
        self.protocol_handler = None  # Main protocol handler
        self.server_thread = None  # Main server thread
        self.monitor_thread = None  # Connection monitor thread
        
        # Initialize GUI root
        self.root = root if root is not None else tk.Tk()
        self.root.title("Federated Learning Server")
        
        # Initialize configuration with thread safety
        with self._config_lock:
            self.SERVER_CONFIG = copy.deepcopy(DEFAULT_SERVER_CONFIG)
        
        # Initialize server
        self.fl_server = FLServer()
        self.fl_server.SERVER_CONFIG = self.SERVER_CONFIG  # Share configuration
        
        # Initialize server state
        self.running = False
        self.server_socket = None
        self.clients = {}
        self.client_threads = {}
        self.client_buffers = {}
        self.client_sockets = {}  # Track client sockets
        self.model = None
        self.current_round = 0
        
        # Create experiment directory
        self.experiment_dir = create_experiment_dir()
        logger.info(f"Server GUI initialized with experiment directory: {self.experiment_dir}")
        
        # Initialize performance monitoring
        self.transfer_stats = {}
        self.performance_metrics = {
            'total_bytes_sent': 0,
            'total_bytes_received': 0,
            'active_connections': 0,
            'failed_transfers': 0,
            'successful_transfers': 0,
            'average_transfer_speed': 0.0,
            'peak_transfer_speed': 0.0,
            'connection_uptime': {},
            'error_counts': {},
            'reconnection_attempts': {}
        }
        
        # Thread synchronization
        self.server_lock = threading.Lock()
        self.client_locks = {}
        self.transfer_locks = {}
        self.model_update_lock = threading.Lock()
        
        # Performance monitoring
        self.transfer_stats = {}
        self.performance_metrics = {
            'total_bytes_sent': 0,
            'total_bytes_received': 0,
            'active_connections': 0,
            'failed_transfers': 0,
            'successful_transfers': 0,
            'average_transfer_speed': 0.0,
            'peak_transfer_speed': 0.0,
            'connection_uptime': {},
            'error_counts': {},
            'reconnection_attempts': {}
        }
        
        # Connection and transfer settings
        self.connection_settings = {
            'socket_timeout': 60,
            'max_reconnect_attempts': 3,
            'chunk_size': 1024 * 1024,  # 1MB chunks
            'transfer_timeout': 300,  # 5 minutes
            'keepalive_interval': 10,
            'keepalive_retries': 5
        }
        
        # Initialize protocol handler
        self.protocol_handler = ProtocolHandler(
            model=None,  # Will be set after model initialization
            exp_dir="experiments",
            logger=logger
        )
        
        # Initialize thread pool for handling client connections
        self.thread_pool = ThreadPoolExecutor(max_workers=10)
        
        # Setup logging
        self.logger = logger
        
    def _handle_model_chunk(self, message, client_socket):
        """Handle a model chunk message from a client with detailed logging."""
        try:
            start_time = time.time()
            self.logger.info("[MODEL_CHUNK] Starting to process new chunk")
            
            client_id = message.get('client_id')
            if not client_id:
                self.logger.error("[MODEL_CHUNK] Missing client_id in message")
                raise ValueError("Missing client_id in message")

            self.logger.debug(f"[MODEL_CHUNK] Processing chunk from client: {client_id}")

            # Extract chunk information
            payload = message.get('payload', {})
            if not payload:
                self.logger.error("[MODEL_CHUNK] Empty payload received")
                raise ValueError("Missing payload in chunk message")
                
            self.logger.debug(f"[MODEL_CHUNK] Message structure: {list(message.keys())}")
            self.logger.debug(f"[MODEL_CHUNK] Payload structure: {list(payload.keys())}")
            
            chunk_data = payload.get('chunk')
            chunk_index = payload.get('index')
            total_chunks = payload.get('total')
            chunk_checksum = payload.get('checksum')
            
            if any(v is None for v in [chunk_data, chunk_index, total_chunks]):
                raise ValueError("Missing required chunk information")
            
            # Initialize tracking if this is the first chunk
            if client_id not in self.model_chunks:
                self.model_chunks[client_id] = {
                    'chunks': [None] * total_chunks,
                    'total_chunks': total_chunks,
                    'received_chunks': 0,
                    'total_size': 0,
                    'start_time': time.time(),
                    'checksums': [None] * total_chunks
                }
            
            # Validate chunk index
            if not (0 <= chunk_index < total_chunks):
                error_msg = f"Invalid chunk index: {chunk_index}, must be between 0 and {total_chunks-1}"
                logger.error(error_msg)
                self.send_error_response(client_socket, error_msg, 'INVALID_CHUNK_INDEX',
                                      chunk_index=chunk_index,
                                      total_chunks=total_chunks)
                return False
            
            # Process chunk if not already received
            if self.model_chunks[client_id]['chunks'][chunk_index] is None:
                # Verify checksum if provided
                if chunk_checksum:
                    import hashlib
                    received_checksum = hashlib.sha256(chunk_data).hexdigest()
                    if received_checksum != chunk_checksum:
                        error_msg = f"Checksum mismatch for chunk {chunk_index}"
                        logger.error(error_msg)
                        self.send_error_response(client_socket, error_msg, 'CHECKSUM_MISMATCH',
                                              chunk_index=chunk_index,
                                              expected=chunk_checksum,
                                              received=received_checksum)
                        return False
                
                # Store chunk and update progress atomically
                with self.client_lock:
                    self.model_chunks[client_id]['chunks'][chunk_index] = chunk_data
                    self.model_chunks[client_id]['checksums'][chunk_index] = chunk_checksum
                    self.model_chunks[client_id]['received_chunks'] += 1
                    self.model_chunks[client_id]['total_size'] += len(chunk_data)
                    
                    # Calculate progress metrics
                    total_size = self.model_chunks[client_id]['total_size']
                    size_gb = total_size / (1024**3)
                    progress = (self.model_chunks[client_id]['received_chunks'] / total_chunks) * 100
                    elapsed = time.time() - self.model_chunks[client_id]['start_time']
                    transfer_rate = total_size / (elapsed * 1024 * 1024) if elapsed > 0 else 0  # MB/s
                    
                    # Update GUI progress
                    self.progress_var.set(progress)
                    self.transfer_speed_var.set(f"Transfer Speed: {transfer_rate:.1f} MB/s")
                    self.transfer_size_var.set(f"Size: {size_gb:.2f} / {(total_chunks * len(chunk_data) / (1024**3)):.2f} GB")
                    
                    # Log progress milestones with color
                    if int(progress) in [25, 50, 75, 90]:
                        self.log(f"Model transfer {int(progress)}% complete", "info")
                    elif progress == 100:
                        self.log(f"Model transfer completed successfully!", "success")
                    
                    # Update GUI elements
                    self.progress_var.set(progress)
                    self.transfer_status_var.set(f"Receiving model from client {client_id}")
                    self.transfer_size_var.set(f"Size: {size_gb:.2f} GB")
                    self.transfer_rate_var.set(f"Rate: {transfer_rate:.1f} MB/s")
                    self.transfer_time_var.set(f"Time: {elapsed:.1f}s")
                    
                    # Log progress with color
                    progress_msg = (
                        f"Received chunk {chunk_index + 1}/{total_chunks} "
                        f"({progress:.1f}%) - Total: {size_gb:.2f} GB from {client_id} "
                        f"@ {transfer_rate:.1f} MB/s"
                    )
                    self.log(progress_msg, tag='info')
                    logger.info(progress_msg)
                    
                    # Log milestones with success tag
                    milestone_points = [25, 50, 75, 90]
                    if any(m-1 < progress <= m for m in milestone_points):
                        self.log(f"🎉 Model transfer {progress:.0f}% complete!", tag='success')
                
                # Send acknowledgment
                ack_message = {
                    'type': MessageType.MODEL_CHUNK_ACK.value,
                    'payload': {
                        'status': 'ok',
                        'chunk_index': chunk_index,
                        'total_received': self.model_chunks[client_id]['received_chunks'],
                        'total_chunks': total_chunks,
                        'total_size': size_gb,
                        'progress': progress,
                        'transfer_rate': transfer_rate,
                        'processing_time': time.time() - start_time
                    }
                }
                
                try:
                    with getattr(self, 'client_send_locks', {}).get(client_id, threading.Lock()):
                        if not self._send_with_retry(client_socket, ack_message, timeout=30):
                            raise ConnectionError("Failed to send chunk acknowledgment")
                except Exception as e:
                    logger.error(f"Error sending chunk acknowledgment: {str(e)}")
                    raise
                
                # Check if transfer is complete
                if self.model_chunks[client_id]['received_chunks'] == total_chunks:
                    logger.info(
                        f"Transfer complete from {client_id} - "
                        f"Total size: {size_gb:.2f} GB, "
                        f"Rate: {transfer_rate:.2f} GB/s"
                    )
                    try:
                        # Reconstruct model and signature from chunks
                        model_data = bytearray()
                        signature = None
                        
                        for i, chunk in enumerate(self.model_chunks[client_id]['chunks']):
                            if chunk is None:
                                raise ValueError("Missing chunk in reconstruction")
                            if i == len(self.model_chunks[client_id]['chunks']) - 1:
                                # Last chunk contains signature
                                signature = chunk
                            else:
                                model_data.extend(chunk)
                            # Explicitly delete the chunk after use
                            del self.model_chunks[client_id]['chunks'][i]
                            self.model_chunks[client_id]['chunks'][i] = None
                        
                        if not signature:
                            raise ValueError("Missing signature in model chunks")
                            
                        # Securely deserialize model
                        try:
                            weights = self.serializer.deserialize_model_weights(model_data, signature)
                        except Exception as e:
                            error_msg = f"Model deserialization or verification failed: {str(e)}"
                            logger.error(error_msg)
                            self.log(error_msg, "error")
                            raise
                        
                        # Store model and update state
                        with self.client_lock:
                            self.client_weights[client_id] = weights
                            self.received_models_count += 1
                        
                        success_msg = f"Successfully reconstructed model for client {client_id}"
                        logger.info(success_msg)
                        self.log(success_msg, "success")
                        
                        # Send completion message
                        complete_message = {
                            'type': MessageType.MODEL_UPDATE_PROCESSED.value,
                            'payload': {
                                'status': 'success',
                                'round': self.current_round,
                                'process_time': time.time() - start_time
                            }
                        }
                        
                        # Send with proper locking and retry
                        with getattr(self, 'client_send_locks', {}).get(client_id, threading.Lock()):
                            if not self._send_with_retry(client_socket, complete_message):
                                raise ConnectionError("Failed to send completion message")
                        
                        # Clean up chunks and force garbage collection
                        with self.client_lock:
                            if client_id in self.model_chunks:
                                # Clear all chunks first
                                self.model_chunks[client_id]['chunks'] = None
                                # Remove the entire entry
                                del self.model_chunks[client_id]
                                
                        # Force garbage collection after large memory operations
                        import gc
                        gc.collect()
                        
                        # Check if we can start aggregation
                        with self.client_lock:
                            active_clients = getattr(self, 'active_clients', [])
                            if self.received_models_count == len(active_clients):
                                success_msg = "All models received, starting aggregation"
                                logger.info(success_msg)
                                self.log(success_msg, "success")
                                self.root.after(0, self.aggregate_and_update)
                            else:
                                remaining = len(active_clients) - self.received_models_count
                                logger.info(f"Waiting for {remaining} more models...")
                        
                        return True
                        
                    except Exception as reconstruction_error:
                        error_msg = f"Error in model reconstruction: {str(reconstruction_error)}"
                        logger.error(error_msg)
                        self.log(error_msg, "error")
                        # Clean up on failure
                        complete_model = None
                        with self.client_lock:
                            if client_id in self.model_chunks:
                                del self.model_chunks[client_id]
                        return False
            
            return True
            
        except Exception as e:
            error_msg = f"Error processing model chunk: {str(e)}"
            logger.error(error_msg)
            self.log(error_msg, "error")
            return False
            
    def __init__(self, root):
        """Initialize the Server GUI with all required components."""
        # Initialize thread synchronization objects first
        self.client_lock = threading.Lock()  # Main lock for client state
        self.socket_lock = threading.Lock()  # Lock for socket operations
        self.model_lock = threading.Lock()  # Lock for model updates
        self._config_lock = threading.Lock()  # Lock for configuration access
        # Session-level lock to guard start/stop and session-wide operations
        self.session_lock = threading.Lock()
        
        # Initialize server state
        self.server_running = False
        self.training_active = False
        self.current_round = 0
        self.received_models_count = 0
        
        # Initialize model state
        self.model = None
        self.protocol_handler = None
        self.server_socket = None
        
        # Initialize client management structures with defaults
        self.clients = {}  # Main client registry
        self.client_locks = {}  # Per-client locks
        self.client_sockets = {}  # Client sockets
        self.client_protocols = {}  # Client protocol handlers
        self.transfer_locks = {}  # Transfer locks
        self.client_buffers = {}  # Client buffers
        self.model_chunks = {}  # Track model chunks
        self.client_weights = {}  # Track client weights
        
        # Initialize experiment tracking
        self.exp_dir = create_experiment_dir()
        self.tracker = ExperimentTracker(self.exp_dir)
        self.timer = Timer()
        
        # Initialize GUI
        self.root = root
        self.root.title("FL Central Aggregator")
        
        # Initialize all locks first
        self.client_lock = threading.Lock()  # Main lock for client state
        self.socket_lock = threading.Lock()  # Lock for socket operations
        self.training_lock = threading.Lock()  # Lock for training state
        self.model_lock = threading.Lock()  # Lock for model updates
        self.config_lock = threading.Lock()  # Lock for configuration access
        
        # Set up recovery directory for partial transfers
        self.recovery_dir = os.path.join(self.exp_dir, 'recovery')
        os.makedirs(self.recovery_dir, exist_ok=True)
        
        # Initialize secure serialization and authentication
        server_secret = os.urandom(32)  # Generate secure random key
        self.serializer = SecureSerializer(server_secret)
        self.authenticator = ClientAuthenticator(server_secret)
        
        # Server state (thread-safe with locks)
        self._server_running = False  # Protected by client_lock
        self._selected_model = None  # Protected by client_lock
        self._server_config = copy.deepcopy(SERVER_CONFIG)  # Protected by config_lock
        self._training_config = copy.deepcopy(TRAINING_CONFIG)  # Protected by config_lock
        self.server_socket = None
        self.protocol_handler = None
        
        # Initialize client tracking structures
        self.clients = {}  # Main client registry
        self.client_send_locks = {}  # Per-client send locks
        self.connection_states = {}  # Client connection states
        self.client_metrics = {}  # Client training metrics
        self.client_weights = {}  # Client model weights
        self.model_chunks = {}  # Model chunk tracking
        
        # Initialize training and chunk management
        from server.training_state import TrainingStateManager
        from server.chunk_manager import ChunkManager
        
        self.training_manager = TrainingStateManager()
        if not hasattr(self, 'recovery_dir'):
            self.recovery_dir = os.path.join(self.exp_dir, 'recovery')
            os.makedirs(self.recovery_dir, exist_ok=True)
        self.chunk_manager = ChunkManager(self.recovery_dir)
        
        # Initialize model chunks dict
        self.model_chunks = {}
        
        # Initialize active clients set
        self.active_clients = set()
        
        # Training state (protected by training_lock)
        self.training_active = False
        self.current_round = 0
        self.max_rounds = TRAINING_CONFIG['rounds']
        self.local_epochs = TRAINING_CONFIG['epochs']
        self.batch_size = TRAINING_CONFIG['batch_size']
        self.received_models_count = 0  # Track received model updates
        
        # Model initialization (protected by model_lock)
        try:
            self.model = FederatedAutoencoder(
                input_dim=123,  # Match client data dimensions
                **TRAINING_CONFIG.get('model_config', {})
            )
            logger.info("Model initialized successfully with input_dim=123")
        except Exception as e:
            logger.error(f"Failed to initialize model: {str(e)}")
            self.model = None
            raise  # Re-raise to prevent server start with failed model
        
        # Statistics and monitoring
        self.stats = {
            'start_time': None,
            'total_bytes_transferred': 0,
            'total_models_processed': 0,
            'active_transfers': 0,
            'failed_transfers': 0,
            'last_aggregation_time': None
        }
        
        # Set up recovery directory for partial transfers
        self.recovery_dir = os.path.join(self.exp_dir, 'recovery')
        os.makedirs(self.recovery_dir, exist_ok=True)
        
        # Initialize GUI elements
        self.setup_gui()
        
        # Set up logging
        logger.info(f"Server GUI initialized with experiment directory: {self.exp_dir}")
        self.log("Server initialized and ready to start")

    @property
    def server_running(self):
        """Thread-safe access to server running state."""
        with self.client_lock:
            return self._server_running

    @server_running.setter
    def server_running(self, value):
        """Thread-safe setter for server running state."""
        with self.client_lock:
            self._server_running = value

    @property
    def selected_model(self):
        """Thread-safe access to selected model."""
        with self.client_lock:
            return self._selected_model

    @selected_model.setter 
    def selected_model(self, value):
        """Thread-safe setter for selected model."""
        with self.client_lock:
            self._selected_model = value

    @property 
    def server_config(self):
        """Thread-safe access to server configuration."""
        with self.config_lock:
            return self._server_config

    @server_config.setter
    def server_config(self, value):
        """Thread-safe setter for server configuration."""
        with self.config_lock:
            self._server_config = value
            
    @property
    def training_config(self):
        """Thread-safe access to training configuration."""
        with self.config_lock:
            return self._training_config

    @training_config.setter
    def training_config(self, value):
        """Thread-safe setter for training configuration."""
        with self.config_lock:
            self._training_config = value
        
    def _check_connection(self, sock, send_test=False):
        """Check if a socket connection is still valid with optional connectivity test."""
        try:
            # Get socket status
            err = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
            if err != 0:
                logger.error(f"Socket error status: {err}")
                return False
                
            # Check basic socket properties
            if sock.fileno() == -1:
                logger.error("Socket is closed")
                return False
                
            try:
                remote_addr = sock.getpeername()
                if not remote_addr:
                    logger.error("Cannot get peer name")
                    return False
            except:
                logger.error("Socket is not connected")
                return False
                
            if send_test:
                # Send a quick test message
                try:
                    # Save current timeout
                    old_timeout = sock.gettimeout()
                    sock.settimeout(5)  # Short timeout for test
                    
                    try:
                        # Send test message
                        test_msg = {
                            'type': 'connection_test',
                            'timestamp': time.time()
                        }
                        msg_bytes = json.dumps(test_msg).encode('utf-8')
                        sock.sendall(len(msg_bytes).to_bytes(4, byteorder='big'))
                        sock.sendall(msg_bytes)
                        
                        # Wait for response
                        resp_len = int.from_bytes(sock.recv(4), byteorder='big')
                        resp_data = b''
                        while len(resp_data) < resp_len:
                            chunk = sock.recv(min(4096, resp_len - len(resp_data)))
                            if not chunk:
                                logger.error("Connection test failed - no response")
                                return False
                            resp_data += chunk
                            
                        # Verify response
                        response = json.loads(resp_data.decode('utf-8'))
                        if response.get('type') != 'connection_test_response':
                            logger.error("Invalid connection test response")
                            return False
                            
                    finally:
                        # Restore original timeout
                        sock.settimeout(old_timeout)
                        
                except Exception as e:
                    logger.error(f"Connection test failed: {str(e)}")
                    return False
                
            return True
        except Exception as e:
            logger.error(f"Error checking connection: {str(e)}")
            return False

    def _validate_client_state(self, client_id, client_socket=None) -> bool:
        """Validate that a client is known, registered, and its socket is healthy.

        Returns True if the client appears valid and connected, False otherwise.
        """
        try:
            with self.client_lock:
                client = self.clients.get(client_id)
                if not client:
                    logger.error(f"Client {client_id} not found in server state")
                    return False

                # Ensure client is registered
                if not client.get('registered', False):
                    logger.error(f"Client {client_id} is not registered")
                    return False

                # Prefer stored socket but allow caller-supplied socket
                sock = client.get('socket') or client_socket

            if not sock:
                logger.error(f"No socket available for client {client_id}")
                return False

            # Validate socket health
            try:
                # Check if socket is still connected
                sock.getpeername()
                
                # Check last activity time
                last_seen = client.get('last_seen', 0)
                if time.time() - last_seen > 300:  # 5 minute timeout
                    logger.error(f"Client {client_id} connection timed out")
                    return False
                    
                # Verify connection state
                state = self.connection_states.get(client_id, {})
                if state.get('consecutive_timeouts', 0) > 3:
                    logger.error(f"Client {client_id} has too many timeouts")
                    return False
                    
            except (socket.error, OSError):
                logger.error(f"Socket validation failed for client {client_id}")
                return False

            # Basic socket validation
            try:
                if sock.fileno() == -1:
                    logger.warning(f"Socket for client {client_id} appears closed")
                    return False
                sock.getpeername()
            except Exception as e:
                logger.warning(f"Socket validation failed for client {client_id}: {e}")
                return False

            return True
        except Exception as e:
            logger.error(f"Error validating client state for {client_id}: {e}")
            return False
            
    def handle_model_init(self, client_id, payload, client_socket):
        """Handle model initialization request from client."""
        try:
            logger.info(f"Handling model init from client {client_id}")
            
            # Validate payload
            data_info = payload.get('data_info', {})
            model_info = payload.get('model_info', {})
            
            if not data_info or not model_info:
                raise ValueError("Missing data_info or model_info in payload")
                
            # Update client info
            with self.client_lock:
                if client_id in self.clients:
                    self.clients[client_id].update({
                        'data_info': data_info,
                        'model_info': model_info,
                        'training_ready': True
                    })
                    
            # Prepare response with training configuration
            response = {
                'type': 'model_init_response',
                'status': 'success',
                'timestamp': time.time(),
                'payload': {
                    'config': {
                        'max_rounds': self.max_rounds,
                        'local_epochs': self.local_epochs,
                        'batch_size': self.batch_size,
                        'current_round': self.current_round,
                        'model_config': {
                            'learning_rate': 0.001,
                            'optimizer_config': {
                                'type': 'adam',
                                'params': {'beta_1': 0.9, 'beta_2': 0.999}
                            }
                        }
                    }
                }
            }
            
            # Send response
            if not self._send_with_timeout(client_socket, response):
                raise Exception("Failed to send model init response")
                
            logger.info(f"Model init response sent to client {client_id}")
            return True
            
        except Exception as e:
            logger.error(f"Error handling model init from {client_id}: {str(e)}")
            error_response = {
                'type': 'error',
                'error': 'Model initialization failed',
                'details': str(e)
            }
            try:
                self._send_with_timeout(client_socket, error_response)
            except:
                pass
            return False
            
    def _save_partial_transfer(self, client_id):
        """Save partial transfer state for potential recovery."""
        try:
            state = self.connection_states[client_id]
            if state['transfer_state']:
                # Save to temporary file
                save_path = os.path.join(self.exp_dir, f"partial_transfer_{client_id}_{int(time.time())}.tmp")
                with open(save_path, 'wb') as f:
                    pickle.dump(state['transfer_state'], f)
                logger.info(f"Saved partial transfer state for {client_id}")
                return save_path
        except Exception as e:
            logger.error(f"Error saving partial transfer: {str(e)}")
        return None

    def _process_complete_model(self, client_id, client_socket):
        """Process a complete model after receiving all chunks with enhanced validation and recovery."""
        try:
            # Update connection state
            self._update_connection_state(client_id, transfer_state='processing')
            
            client_chunks = self.model_chunks[client_id]
            total_size = sum(len(chunk) if chunk else 0 for chunk in client_chunks['chunks'])
            logger.info(f"Processing complete model from {client_id} (Size: {total_size/1024/1024:.2f} MB)")
            
            # Verify all chunks are present and validate checksums
            missing_chunks = []
            invalid_checksums = []
            for i, (chunk, checksum) in enumerate(zip(client_chunks['chunks'], client_chunks.get('checksums', []))):
                if chunk is None:
                    missing_chunks.append(i)
                elif checksum:
                    chunk_hash = hashlib.sha256(chunk).hexdigest()
                    if chunk_hash != checksum:
                        invalid_checksums.append(i)
                        
            if missing_chunks or invalid_checksums:
                raise ValueError(
                    f"Model validation failed - Missing chunks: {missing_chunks}, "
                    f"Invalid checksums: {invalid_checksums}"
                )
            
            # Reconstruct model with memory monitoring
            try:
                import psutil
                process = psutil.Process()
                start_mem = process.memory_info().rss
                
                # Reconstruct in chunks to manage memory
                complete_model = bytearray()
                chunk_size = 0
                for chunk in client_chunks['chunks']:
                    complete_model.extend(chunk)
                    chunk_size += len(chunk)
                    chunk = None  # Free memory immediately
                    
                    # Check memory usage
                    current_mem = process.memory_info().rss
                    if current_mem - start_mem > 1024*1024*1024:  # 1GB threshold
                        raise MemoryError("Memory usage exceeded threshold during reconstruction")
                        
            except ImportError:
                # Fallback if psutil not available
                complete_model = bytearray()
                for chunk in client_chunks['chunks']:
                    complete_model.extend(chunk)
                    chunk = None
            
            # Verify final size
            if len(complete_model) != client_chunks['total_size']:
                raise ValueError(f"Size mismatch: expected {client_chunks['total_size']}, got {len(complete_model)}")
            
            # Deserialize with timeout protection
            from concurrent.futures import ThreadPoolExecutor, TimeoutError
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(pickle.loads, complete_model)
                try:
                    model_data = future.result(timeout=60)  # 60 second timeout
                except TimeoutError:
                    raise TimeoutError("Model deserialization timed out")
            
            # Store in client weights with backup
            with self.client_lock:
                # Backup existing weights if any
                if client_id in self.client_weights:
                    backup_path = os.path.join(self.exp_dir, f"weights_backup_{client_id}_{int(time.time())}.pkl")
                    with open(backup_path, 'wb') as f:
                        pickle.dump(self.client_weights[client_id], f)
                
                self.client_weights[client_id] = model_data
            
            # Calculate statistics
            end_time = time.time()
            process_time = end_time - client_chunks['start_time']
            transfer_rate = total_size / process_time / (1024*1024)  # MB/s
            
            # Send processed confirmation with detailed stats
            processed_response = {
                'type': MessageType.MODEL_UPDATE_PROCESSED.value,
                'payload': {
                    'status': 'ok',
                    'round': getattr(self, 'current_round', 0),
                    'process_time': process_time,
                    'transfer_rate': transfer_rate,
                    'total_size': total_size,
                    'validation': 'success'
                }
            }
            
            with getattr(self, 'client_send_locks', {}).get(client_id, threading.Lock()):
                self._send_with_retry(client_socket, processed_response, timeout=60)
                
            # Clean up chunks to free memory
            del self.model_chunks[client_id]
            
            logger.info(f"Successfully reconstructed and processed model from {client_id}")
            
            # Check for aggregation
            if len(self.client_weights) >= getattr(self.protocol_handler, 'min_clients', 1):
                logger.info("Sufficient models received, initiating aggregation")
                self.aggregate_and_update()
                
        except Exception as e:
            logger.error(f"Error processing complete model from {client_id}: {str(e)}")
            if client_id in self.model_chunks:
                del self.model_chunks[client_id]
                
    def _send_with_timeout(self, sock, message, timeout=30):
        """Send a message with timeout."""
        try:
            # Check connection with test message for important messages
            needs_test = message.get('type') in {
                'model_update_ack', 
                'model_chunk_ack',
                'training_start',
                'training_complete',
                'error'
            }
            if not self._check_connection(sock, send_test=needs_test):
                logger.error("Connection is no longer valid")
                return False
            
            # Set socket timeout and keepalive
            sock.settimeout(timeout)
            
            # Configure TCP keepalive for connection stability
            try:
                sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                if hasattr(socket, 'TCP_KEEPIDLE'):  # Linux
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 10)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5)
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
                elif hasattr(socket, 'TCP_KEEPALIVE'):  # macOS/BSD
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPALIVE, 10)
            except Exception as e:
                logger.warning(f"Could not set TCP keepalive: {e}")
            
            # Check if socket is still connected
            try:
                sock.getpeername()
            except Exception:
                logger.error("Socket no longer connected")
                return False
                
            # Serialize message
            if isinstance(message, (bytes, bytearray)):
                message_bytes = message
            else:
                message_bytes = json.dumps(message, default=str).encode('utf-8')
                
            # Send message length first and message; catch send errors
            length = len(message_bytes)
            try:
                # Save current timeout and set a longer timeout for sends
                old_timeout = sock.gettimeout()
                sock.settimeout(30)  # 30 second timeout for sends
                
                # Print to terminal for visibility
                try:
                    print(f"[SERVER SEND] type={message.get('type')} length={length}")
                except Exception:
                    pass

                # Send length prefix and message in smaller chunks if needed
                length_bytes = length.to_bytes(4, byteorder='big')
                total_sent = 0
                while total_sent < len(length_bytes):
                    sent = sock.send(length_bytes[total_sent:])
                    if sent == 0:
                        raise RuntimeError("Socket connection broken")
                    total_sent += sent

                total_sent = 0
                while total_sent < len(message_bytes):
                    sent = sock.send(message_bytes[total_sent:])
                    if sent == 0:
                        raise RuntimeError("Socket connection broken")
                    total_sent += sent
                
                # Restore original timeout
                sock.settimeout(old_timeout)
                return True
                
            except Exception as e:
                logger.error(f"Socket send error: {str(e)}")
                try:
                    import traceback; traceback.print_exc()
                except Exception:
                    pass
                # Try to restore timeout before returning
                try:
                    sock.settimeout(old_timeout)
                except:
                    pass
                # Do not raise here; return False so caller can decide what to do
                return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error in send_with_timeout: {str(e)}")
            return False

    def send_error_response(self, sock, error_message: str, error_type: str = "ERROR"):
        """Send error response to client."""
        error_msg = {
            'type': error_type,
            'timestamp': time.time(),
            'payload': {
                'error': error_message,
                'status': 'error'
            }
        }
        self._send_with_retry(sock, error_msg)

    def _send_with_retry(self, sock, message, retries=3, delay=1.0, timeout=30):
        """Send message with retry and logging."""
        msg_type = message.get('type', 'unknown') if isinstance(message, dict) else 'unknown'
        
        for attempt in range(1, retries + 1):
            try:
                # Verify socket is still connected
                try:
                    sock.getpeername()
                except Exception:
                    logger.warning(f"Socket disconnected before attempt {attempt}")
                    if attempt == retries:
                        return False
                    time.sleep(delay)
                    continue

                # For welcome message, add extra preparation
                if msg_type == 'welcome':
                    # Ensure socket is in blocking mode
                    sock.setblocking(True)
                    # Reset socket state
                    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                    
                # Try to send with increased timeout for welcome message
                if msg_type == 'welcome':
                    ok = self._send_with_timeout(sock, message, timeout=60)
                else:
                    ok = self._send_with_timeout(sock, message, timeout=timeout)
                    
                if ok:
                    return True
                    
                logger.warning(f"Retry {attempt} failed for message type: {msg_type}")
                time.sleep(delay)
                delay *= 2
                
            except Exception as e:
                logger.error(f"Error during send attempt {attempt}: {str(e)}")
                if attempt == retries:
                    break
                time.sleep(delay)
                delay *= 2
                
        logger.error(f"All retries failed for message type: {msg_type}")
        return False
            
    def _receive_with_timeout(self, sock, timeout=30):
        """Receive a message with timeout."""
        try:
            # First check if connection is still valid
            if not self._check_connection(sock):
                logger.error("Connection is no longer valid")
                return None
                
            # Set socket timeout
            sock.settimeout(timeout)
            
            # Receive message length (4 bytes)
            length_bytes = sock.recv(4)
            if not length_bytes:
                raise ConnectionError("Connection closed by peer")
                
            message_length = int.from_bytes(length_bytes, byteorder='big')
            
            # Receive the actual message
            message_bytes = b""
            remaining = message_length
            
            while remaining > 0:
                chunk = sock.recv(min(4096, remaining))
                if not chunk:
                    raise ConnectionError("Connection closed while receiving message")
                message_bytes += chunk
                remaining -= len(chunk)
                
            # Try to decode and parse the message
            try:
                message_str = message_bytes.decode('utf-8')
                message = json.loads(message_str)
                logger.info(f"Received message type: {message.get('type')}")
                return message
            except json.JSONDecodeError as e:
                logger.error(f"Failed to decode JSON: {str(e)}")
                return None
                
        except socket.timeout:
            logger.warning("Socket timeout while receiving")
            return None
        except ConnectionError as e:
            logger.error(f"Connection error: {str(e)}")
            return None
        except Exception as e:
            logger.error(f"Error in receive_with_timeout: {str(e)}")
            return None
        
    def setup_gui(self):
        """Set up the GUI elements."""
        # Create main frame
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Status variable and label
        self.status_var = tk.StringVar(value="Server Status: Stopped")
        ttk.Label(self.main_frame, textvariable=self.status_var).grid(row=0, column=0, columnspan=2, pady=5)
        
        # Control buttons
        button_frame = ttk.Frame(self.main_frame)
        button_frame.grid(row=1, column=0, columnspan=2, pady=5)
        
        # Create log text widget with scrollbar
        self.log_frame = ttk.LabelFrame(self.main_frame, text="Server Logs", padding="5")
        self.log_frame.grid(row=2, column=0, columnspan=2, padx=5, pady=5, sticky="nsew")
        
        self.log_text = tk.Text(self.log_frame, height=10, width=50)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        
        log_scrollbar = ttk.Scrollbar(self.log_frame, orient="vertical", command=self.log_text.yview)
        log_scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text['yscrollcommand'] = log_scrollbar.set
        
        # Configure text tags for colored output
        self.log_text.tag_configure("success", foreground="green")
        self.log_text.tag_configure("error", foreground="red")
        self.log_text.tag_configure("warning", foreground="orange")
        self.log_text.tag_configure("info", foreground="blue")
        
        # Progress tracking frame
        self.progress_frame = ttk.LabelFrame(self.main_frame, text="Model Transfer Progress", padding="5")
        self.progress_frame.grid(row=3, column=0, columnspan=2, padx=5, pady=5, sticky="nsew")
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.progress_frame, mode='determinate', variable=self.progress_var)
        self.progress_bar.grid(row=0, column=0, columnspan=2, padx=5, pady=5, sticky="ew")
        
        # Transfer statistics
        self.transfer_stats_frame = ttk.Frame(self.progress_frame)
        self.transfer_stats_frame.grid(row=1, column=0, columnspan=2, sticky="ew")
        
        self.transfer_speed_var = tk.StringVar(value="Transfer Speed: 0 KB/s")
        self.transfer_size_var = tk.StringVar(value="Size: 0 / 0 KB")
        
        ttk.Label(self.transfer_stats_frame, textvariable=self.transfer_speed_var).grid(row=0, column=0, padx=5, sticky="w")
        ttk.Label(self.transfer_stats_frame, textvariable=self.transfer_size_var).grid(row=0, column=1, padx=5, sticky="e")
        
        self.server_button = ttk.Button(button_frame, text="Start Server", command=self.toggle_server)
        self.server_button.grid(row=0, column=0, padx=5)
        
        ttk.Button(button_frame, text="Stop Server", command=self.stop_server).grid(row=0, column=1, padx=5)
        
        # Training progress
        self.progress_var = tk.StringVar(value=f"Round: 0/{self.max_rounds}")
        ttk.Label(self.main_frame, textvariable=self.progress_var).grid(row=2, column=0, columnspan=2, pady=5)
        
        # Connected clients frame
        client_frame = ttk.LabelFrame(self.main_frame, text="Connected Clients", padding="5")
        client_frame.grid(row=3, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        self.client_list = tk.Listbox(client_frame, height=5)
        self.client_list.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # Add scrollbar to client list
        client_scroll = ttk.Scrollbar(client_frame, orient="vertical", command=self.client_list.yview)
        client_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.client_list.configure(yscrollcommand=client_scroll.set)
        
        # Transfer Progress Frame
        progress_frame = ttk.LabelFrame(self.main_frame, text="Model Transfer Status", padding="5")
        progress_frame.grid(row=3, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        # Client Transfer Status
        self.transfer_status_var = tk.StringVar(value="No active transfers")
        ttk.Label(progress_frame, textvariable=self.transfer_status_var).grid(row=0, column=0, columnspan=2, sticky=(tk.W))
        
        # Progress Bar
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(progress_frame, mode='determinate', variable=self.progress_var)
        self.progress_bar.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), pady=5)
        
        # Transfer Stats
        stats_frame = ttk.Frame(progress_frame)
        stats_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E))
        
        self.transfer_size_var = tk.StringVar(value="Size: 0 MB")
        self.transfer_rate_var = tk.StringVar(value="Rate: 0 MB/s")
        self.transfer_time_var = tk.StringVar(value="Time: 0s")
        
        ttk.Label(stats_frame, textvariable=self.transfer_size_var).grid(row=0, column=0, padx=5)
        ttk.Label(stats_frame, textvariable=self.transfer_rate_var).grid(row=0, column=1, padx=5)
        ttk.Label(stats_frame, textvariable=self.transfer_time_var).grid(row=0, column=2, padx=5)
        
        # Log frame
        log_frame = ttk.LabelFrame(self.main_frame, text="Server Log", padding="5")
        log_frame.grid(row=4, column=0, columnspan=2, pady=5, sticky=(tk.W, tk.E))
        
        self.log_text = tk.Text(log_frame, height=10, width=50)
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E))
        
        # Add scrollbar to log
        log_scroll = ttk.Scrollbar(log_frame, orient="vertical", command=self.log_text.yview)
        log_scroll.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.log_text.configure(yscrollcommand=log_scroll.set)
        
        # Add tags for colored logging
        self.log_text.tag_configure('success', foreground='green')
        self.log_text.tag_configure('error', foreground='red')
        self.log_text.tag_configure('warning', foreground='orange')
        self.log_text.tag_configure('info', foreground='blue')
        
        # Configure grid weights for resizing
        self.main_frame.columnconfigure(0, weight=1)
        client_frame.columnconfigure(0, weight=1)
        log_frame.columnconfigure(0, weight=1)
        
    def toggle_server(self):
        if not self.server_running:
            self.start_server()
        else:
            self.stop_server()
            
    def start_server(self):
        """Start the server with enhanced reliability and connection management."""
        with self.session_lock:
            if self.server_running:
                logger.warning("Server is already running")
                return
            
            try:
                # Initialize or validate model first
                with self.model_lock:
                    if not self.model:
                        try:
                            # Initialize model with default configuration
                            self.model = FederatedAutoencoder(input_dim=123)
                            logger.info("Model initialized with default configuration")
                        except Exception as e:
                            error_msg = f"Failed to initialize model: {str(e)}"
                            logger.error(error_msg, exc_info=True)
                            raise RuntimeError(error_msg) from e
                
                # Initialize protocol handler
                if not self.protocol_handler:
                    try:
                        with self.model_lock:
                            exp_dir = os.path.join("experiments", f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                            self.protocol_handler = ProtocolHandler(
                                model=self.model,
                                exp_dir=exp_dir,
                                logger=logger
                            )
                            logger.info(f"Protocol handler initialized with experiment directory: {exp_dir}")
                    except Exception as e:
                        error_msg = f"Failed to initialize protocol handler: {str(e)}"
                        logger.error(error_msg, exc_info=True)
                        raise RuntimeError(error_msg) from e
                        
                try:
                    # Initialize server socket with optimized settings
                    self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    
                    # Enable address reuse (SO_REUSEPORT is not available on Windows)
                    self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
                    
                    # Configure send/receive buffers
                    buffer_size = max(8388608, SERVER_CONFIG['chunk_size'])  # At least 8MB
                    self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_size)
                    self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, buffer_size)
                    
                    # Enable TCP keepalive and configure parameters
                    self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    self.server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # Disable Nagle's algorithm
                    
                    logger.info("Server socket initialized with optimized settings")
                    
                    # Platform-specific optimizations
                    if os.name == 'nt':  # Windows
                        try:
                            # Configure keepalive: enable=1, timeout=30s, interval=5s
                            self.server_socket.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 30000, 5000))
                            # Try enabling TCP fast open if supported
                            self.server_socket.setsockopt(socket.IPPROTO_TCP, 0x0F, 1)
                            logger.info("Windows-specific socket optimizations applied")
                        except Exception as e:
                            logger.warning(f"Could not apply Windows-specific socket optimizations: {e}")
                    else:  # Linux/Unix
                        try:
                            # Configure keepalive parameters
                            self.server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30)  # Start after 30s
                            self.server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5)  # 5s interval
                            self.server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)    # 3 probes
                            # Enable TCP fast open
                            self.server_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_FASTOPEN, 5)
                            logger.info("Unix-specific socket optimizations applied")
                        except Exception as e:
                            logger.warning(f"Could not apply Unix-specific socket optimizations: {e}")
                except Exception as e:
                    error_msg = f"Failed to initialize server socket: {str(e)}"
                    logger.error(error_msg, exc_info=True)
                    raise RuntimeError(error_msg) from e

                # Bind and configure listening
                try:
                    self.server_socket.bind((SERVER_CONFIG['host'], SERVER_CONFIG['port']))
                    backlog = min(socket.SOMAXCONN, max(SERVER_CONFIG['max_clients'] * 2, 128))
                    self.server_socket.listen(backlog)  # Increased backlog for connection spikes
                    self.server_socket.settimeout(1.0)  # 1-second timeout for accept()
                    logger.info(f"Server socket bound to {SERVER_CONFIG['host']}:{SERVER_CONFIG['port']}")
                except Exception as e:
                    error_msg = f"Failed to bind server socket: {str(e)}"
                    logger.error(error_msg, exc_info=True)
                    raise RuntimeError(error_msg) from e

                # Initialize protocol handler with thread safety
                try:
                    with self.model_lock:
                        self.protocol_handler = ProtocolHandler(
                            model=self.model, 
                            exp_dir=os.path.join("experiments", f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}"),
                            logger=logger
                        )
                        logger.info("Protocol handler initialized successfully")
                except Exception as e:
                    error_msg = f"Failed to initialize protocol handler: {str(e)}"
                    logger.error(error_msg, exc_info=True)
                    raise RuntimeError(error_msg) from e

                # Initialize client tracking with thread safety
                with self.client_lock:
                    self.clients = {}  # Reset client registry
                    self.client_weights = {}  # Reset client weights
                    self.client_protocols = {}  # Reset protocol handlers
                    self.client_sockets = {}  # Reset socket tracking
                    self.client_locks = {}  # Reset client locks
                    self.model_chunks = {}  # Reset model chunks tracking
                    logger.info("Client tracking structures initialized")

                # Update server state and UI
                try:
                    self.server_running = True
                    logger.info("Server state updated")
                    
                    # Update UI
                    self.server_button.configure(text="Stop Server")
                    self.status_var.set("Server Status: Running")
                    logger.info("UI updated")
                    
                    # Start server thread
                    self.server_thread = threading.Thread(target=self.run_server)
                    self.server_thread.daemon = True
                    self.server_thread.start()
                    logger.info("Server thread started")
                    
                    # Start connection monitor thread
                    self.monitor_thread = threading.Thread(target=self.monitor_client_connections)
                    self.monitor_thread.daemon = True
                    self.monitor_thread.start()
                    logger.info("Monitor thread started")
                    
                    self.log(f"Server started on {SERVER_CONFIG['host']}:{SERVER_CONFIG['port']}", "success")
                    logger.info(f"Server started successfully on {SERVER_CONFIG['host']}:{SERVER_CONFIG['port']}")
                except Exception as e:
                    error_msg = f"Failed to start server threads: {str(e)}"
                    logger.error(error_msg, exc_info=True)
                    self.server_running = False
                    raise RuntimeError(error_msg) from e
            except Exception as e:
                # Handle any remaining errors
                self.server_running = False
                self.status_var.set("Server Status: Error")
                self.server_button.configure(text="Start Server")
                error_msg = f"Server startup failed: {str(e)}"
                self.log(error_msg, "error")
                logger.error(error_msg, exc_info=True)
                # Show error to user and attempt cleanup
                tk.messagebox.showerror("Error", error_msg)
                try:
                    self.stop_server()
                except Exception as cleanup_error:
                    logger.error(f"Error during cleanup: {cleanup_error}", exc_info=True)
                raise
            finally:
                if not self.server_running:
                    logger.info("Server startup failed, ensuring cleanup is complete")
                    self.cleanup()
        
    def configure_client_socket(self, client_socket):
        """Configure socket options for optimal performance and reliability."""
        try:
            # Get configuration with thread safety
            with self._config_lock:
                buffer_size = 8 * 1024 * 1024  # 8MB buffer size
                timeout = 30.0  # 30 second timeout
            
            # Basic socket configuration
            client_socket.settimeout(timeout)
            
            # Set buffer sizes
            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_size)
            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, buffer_size)
            
            # Enable TCP optimizations
            client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # Disable Nagle's algorithm
            
            # Enable TCP keepalive
            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            
            # Configure platform-specific TCP keepalive settings
            if hasattr(socket, 'TCP_KEEPIDLE'):
                client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, SERVER_CONFIG['heartbeat_interval'])
            if hasattr(socket, 'TCP_KEEPINTVL'):
                client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, SERVER_CONFIG['heartbeat_interval'])
            if hasattr(socket, 'TCP_KEEPCNT'):
                client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, SERVER_CONFIG['retry']['max_attempts'])
                
            # For Windows specific keepalive settings
            if hasattr(socket, 'SIO_KEEPALIVE_VALS'):
                keepalive_time = SERVER_CONFIG['heartbeat_interval'] * 1000  # Convert to milliseconds
                keepalive_interval = (SERVER_CONFIG['heartbeat_interval'] // 3) * 1000  # More frequent probes
                client_socket.ioctl(socket.SIO_KEEPALIVE_VALS, (1, keepalive_time, keepalive_interval))
                
            # Disable Nagle's algorithm for better latency
            client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            
            return True
            
        except Exception as e:
            logger.error(f"Failed to configure client socket: {str(e)}")
            return False
        try:
            # Basic socket configuration
            client_socket.settimeout(30)  # Initial timeout for handshake
            
            # Enable address reuse
            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            
            # TCP optimizations
            client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # Disable Nagle's algorithm
            
            # Increase buffer sizes (8MB)
            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8388608)
            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8388608)
            
            # Enhanced keepalive settings
            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            # Start sending keepalive probes after 30 seconds of idle
            client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30)
            # Send keepalive probe every 5 seconds
            client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5)
            # Consider connection dead after 3 failed probes
            client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
            
            # Performance optimizations
            client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # Low latency
            
            # Configure socket buffer size based on expected data size
            if SERVER_CONFIG['chunk_size'] > 8388608:  # If chunk size > 8MB
                new_buffer = max(8388608, SERVER_CONFIG['chunk_size'])  # Use at least 8MB
                client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, new_buffer)
                client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, new_buffer)

            # Set TCP keepalive parameters with platform-specific handling
            if hasattr(socket, 'SIO_KEEPALIVE_VALS'):  # Windows
                try:
                    client_socket.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 10000, 3000))
                except AttributeError:
                    logger.warning("Windows-specific keepalive settings not available")
            else:  # Linux/Unix
                try:
                    if hasattr(socket, 'TCP_KEEPIDLE'):
                        client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 10)
                        client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 3)
                        client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
                except AttributeError:
                    logger.warning("Platform-specific TCP keepalive settings not available")

            # Additional TCP optimizations
            try:
                client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)  # Disable Nagle's algorithm
                client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)  # Enable basic keepalive
            except:
                pass

            return True

        except Exception as e:
            logger.error(f"Failed to configure client socket: {str(e)}")
            return False
            
            # Set TCP keepalive parameters with platform-specific handling
            if hasattr(socket, 'SIO_KEEPALIVE_VALS'):  # Windows
                try:
                    client_socket.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 10000, 3000))
                except AttributeError:
                    logger.warning("Windows-specific keepalive settings not available")
            else:  # Linux/Unix
                try:
                    if hasattr(socket, 'TCP_KEEPIDLE'):
                        client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 10)
                        client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 3)
                        client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)
                except AttributeError:
                    logger.warning("Platform-specific TCP keepalive settings not available")
            
            # Additional TCP optimizations
            try:
                # Enable selective acknowledgments
                client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_SACK, 1)
            except (AttributeError, socket.error):
                logger.debug("TCP SACK not available")
                
            try:
                # Set congestion control to BBR if available
                client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_CONGESTION, b'bbr')
            except (AttributeError, socket.error):
                try:
                    # Fallback to CUBIC
                    client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_CONGESTION, b'cubic')
                except (AttributeError, socket.error):
                    logger.debug("Custom TCP congestion control not available")
            
            # Verify buffer sizes were set correctly
            actual_recv_buf = client_socket.getsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF)
            actual_send_buf = client_socket.getsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF)
            
            if actual_recv_buf < 8388608 or actual_send_buf < 8388608:
                logger.warning(f"Buffer sizes smaller than requested: recv={actual_recv_buf}, send={actual_send_buf}")
            
            return True
            
        except socket.error as e:
            logger.error(f"Socket configuration error: {str(e)}")
            return False

    def _init_connection_state(self, client_id):
        """Initialize connection state tracking for a client."""
        state = {
            'connected': True,
            'last_seen': time.time(),
            'transfer_state': None,
            'reconnect_count': 0,
            'total_bytes_received': 0,
            'total_bytes_sent': 0,
            'message_sequence': 0,
            'last_message_id': None,
            'pending_acks': set(),
            'received_chunks': {},
            'transfer_stats': {
                'start_time': None,
                'chunks_received': 0,
                'total_chunks': 0,
                'bytes_received': 0,
                'transfer_rate': 0
            },
            'error_count': 0,
            'last_error': None
        }
        
        with self.client_lock:
            if not hasattr(self, 'connection_states'):
                self.connection_states = {}
            self.connection_states[client_id] = state
            
        return state

    def _update_connection_state(self, client_id, **updates):
        """Update connection state for a client."""
        with self.client_lock:
            if client_id in self.connection_states:
                state = self.connection_states[client_id]
                state.update(updates)
                state['last_seen'] = time.time()
                
                # Check for error thresholds
                if updates.get('error_count', 0) > 5:
                    logger.warning(f"Client {client_id} reached error threshold")
                    self._initiate_client_recovery(client_id)
                    
            else:
                logger.error(f"No connection state for client {client_id}")

    def _initiate_client_recovery(self, client_id):
        """Attempt to recover a client connection."""
        try:
            with self.client_lock:
                if client_id not in self.connection_states:
                    return
                    
                state = self.connection_states[client_id]
                state['reconnect_count'] += 1
                
                if state['transfer_state']:
                    # Save partial progress
                    self._save_partial_transfer(client_id)
                    
                # Reset critical state
                state['pending_acks'].clear()
                state['error_count'] = 0
                state['transfer_state'] = None
                
                logger.info(f"Initiated recovery for client {client_id}")
                
        except Exception as e:
            logger.error(f"Error in client recovery: {str(e)}")

    def handle_client_connection(self, client_socket):
        """Handle a new client connection with enhanced state management."""
        client_address = None
        client_id = None
        try:
                # Get client address for logging
                client_address = client_socket.getpeername()
                logger.info(f"New client connection from {client_address}")
                
                # Initialize socket with basic configuration
                try:
                    client_socket.settimeout(SERVER_CONFIG['socket_timeout']['default'])
                    self.configure_client_socket(client_socket)
                except Exception as e:
                    logger.error(f"Failed to configure client socket: {str(e)}")
                    client_socket.close()
                    return
                
                # Set TCP keepalive and optimize socket
                client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8192*8)
                client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8192*8)
                
                logger.info(f"Socket configured for client from {client_address}")
                
                # Initialize protocol handler for this client
                if not hasattr(self, 'protocol_handler'):
                    with self.model_lock:
                        exp_dir = os.path.join("experiments", f"experiment_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
                        os.makedirs(exp_dir, exist_ok=True)
                        self.protocol_handler = ProtocolHandler(
                            model=self.model,
                            exp_dir=exp_dir,
                            logger=logger
                        )
                
                # Set longer timeout for handshake/registration
                client_socket.settimeout(30)
                
                # Perform handshake
                try:
                    success, client_id = self.protocol_handler.perform_handshake_server(client_socket)
                    if not success or not client_id:
                        raise Exception("Handshake failed")
                        
                    # Wait for registration
                    success, message = self.protocol_handler.receive_message(client_socket)
                    if not success or message.get('type') != MessageType.REGISTER.value:
                        raise Exception("Client registration failed")
                    
                    # Process registration
                    registration = message
                    payload = registration.get('payload', {})
                    
                    with self.client_lock:
                        # Store client info
                        registration_info = {
                            'socket': client_socket,
                            'address': client_address,
                            'last_update': time.time(),
                            'status': 'connected',
                            'info': payload,
                            'connected': True,
                            'last_heartbeat': time.time(),
                            'registered': True,
                            'protocol': self.protocol_handler
                        }
                        
                        # Prepare client config
                        config = {
                            'client_id': client_id,
                            'max_rounds': self.max_rounds,
                            'local_epochs': self.local_epochs,
                            'batch_size': self.batch_size,
                            'current_round': self.current_round,
                            'model_config': {
                                'input_dim': getattr(self.model, 'input_dim', None)
                            },
                            'training_config': {
                                'learning_rate': 0.001,
                                'momentum': 0.9,
                                'validation_split': 0.1
                            }
                        }
                        
                        # Send registration response (use standardized message format)
                        response = {
                            'type': MessageType.REGISTER_RESPONSE.value,
                            'payload': {
                                'status': 'success',
                                'config': config
                            },
                            'timestamp': time.time(),
                            'sequence': self.protocol_handler._get_next_sequence() if hasattr(self.protocol_handler, '_get_next_sequence') else None
                        }

                        if not self.protocol_handler.send_message(client_socket, response):
                            raise Exception("Failed to send registration response")
                            
                        # Store client state
                        self.clients[client_id] = registration_info
                        
                        # Initialize tracking structures
                        self.client_locks[client_id] = threading.Lock()
                        self.transfer_locks[client_id] = threading.Lock()
                        self.client_buffers[client_id] = []
                        self.model_chunks[client_id] = {
                            'chunks': [],
                            'total_chunks': 0,
                            'received_chunks': 0
                        }
                        
                        # Reset socket timeout for normal operation
                        client_socket.settimeout(None)
                        
                        # Log success
                        logger.info(f"Client {client_id} registered successfully from {client_address}")
                        self.log(f"New client {client_id} registered from {client_address}")
                        
                        # Start client handler thread
                        client_handler = threading.Thread(
                            target=self.handle_client,
                            args=(client_socket, client_address, client_id, registration_info),
                            daemon=True
                        )
                        client_handler.start()
                        
                        # Update UI
                        self.root.after(0, self.update_client_list)
                        
                except Exception as e:
                    logger.error(f"Error during handshake/registration: {str(e)}")
                    try:
                        error_response = {
                            'type': MessageType.REGISTER_RESPONSE.value,
                            'payload': {
                                'status': 'error',
                                'error': str(e)
                            },
                            'timestamp': time.time(),
                            'sequence': self.protocol_handler._get_next_sequence() if hasattr(self.protocol_handler, '_get_next_sequence') else None
                        }
                        self.protocol_handler.send_message(client_socket, error_response)
                    except:
                        pass
                    finally:
                        try:
                            client_socket.close()
                        except:
                            pass
                    return
                
        except Exception as e:
            logger.error(f"Error handling client connection: {str(e)}")
            if client_socket:
                try:
                    client_socket.close()
                except:
                    pass

    def _handle_transfer_error(self, client_id, error, client_socket=None):
        """Handle transfer errors with recovery attempts."""
        try:
            logger.error(f"Transfer error for client {client_id}: {str(error)}")
            
            with self.client_lock:
                state = self.connection_states.get(client_id, {})
                state['error_count'] = state.get('error_count', 0) + 1
                state['last_error'] = str(error)
                
                if state.get('transfer_state'):
                    # Save partial progress
                    save_path = self._save_partial_transfer(client_id)
                    if save_path:
                        logger.info(f"Saved partial transfer to {save_path}")
                
                # Check for recovery options
                if state['error_count'] <= 3:  # Allow 3 retry attempts
                    logger.info(f"Attempting recovery for client {client_id}")
                    
                    if client_socket and not self._check_connection(client_socket):
                        # Socket is bad, request client reconnection
                        recovery_msg = {
                            'type': 'recovery_required',
                            'payload': {
                                'reason': 'connection_lost',
                                'resume_point': state.get('message_sequence', 0)
                            }
                        }
                        try:
                            self._send_with_retry(client_socket, recovery_msg)
                        except:
                            pass
                    else:
                        # Socket is okay, request chunk retransmission
                        missing_chunks = self._identify_missing_chunks(client_id)
                        if missing_chunks:
                            retry_msg = {
                                'type': 'chunk_retry_request',
                                'payload': {
                                    'missing_chunks': missing_chunks
                                }
                            }
                            try:
                                self._send_with_retry(client_socket, retry_msg)
                            except:
                                pass
                else:
                    logger.error(f"Error recovery failed for client {client_id}, cleanup required")
                    self._cleanup_failed_transfer(client_id)
                    
        except Exception as recovery_error:
            logger.error(f"Error in transfer error handler: {str(recovery_error)}")

    def _identify_missing_chunks(self, client_id):
        """Identify missing or corrupted chunks for retransmission."""
        try:
            chunks = self.model_chunks.get(client_id, {}).get('chunks', [])
            checksums = self.model_chunks.get(client_id, {}).get('checksums', [])
            missing = []
            
            for i, (chunk, checksum) in enumerate(zip(chunks, checksums)):
                if chunk is None:
                    missing.append(i)
                elif checksum:
                    try:
                        chunk_hash = hashlib.sha256(chunk).hexdigest()
                        if chunk_hash != checksum:
                            logger.warning(f"Chunk {i} checksum mismatch")
                            missing.append(i)
                    except Exception as e:
                        logger.error(f"Error verifying chunk {i}: {str(e)}")
                        missing.append(i)
            
            return missing
            
        except Exception as e:
            logger.error(f"Error identifying missing chunks: {str(e)}")
            return []

    def _cleanup_failed_transfer(self, client_id):
        """Clean up resources after a failed transfer."""
        try:
            with self.client_lock:
                if client_id in self.model_chunks:
                    # Save partial data for debugging with safe serialization
                    try:
                        debug_path = os.path.join(self.exp_dir, f"failed_transfer_{client_id}_{int(time.time())}.debug")
                        debug_data = {
                            'client_id': client_id,
                            'chunks_received': self.model_chunks[client_id]['received_chunks'],
                            'total_chunks': self.model_chunks[client_id]['total_chunks'],
                            'state': self.connection_states.get(client_id, {}),
                            'timestamp': time.time(),
                            'last_error': self.connection_states.get(client_id, {}).get('last_error')
                        }
                        with open(debug_path, 'w') as f:
                            json.dump(debug_data, f, indent=2)
                    except Exception as debug_error:
                        logger.error(f"Error saving debug data for {client_id}: {str(debug_error)}")
                    
                    # Clean up model chunks
                    try:
                        del self.model_chunks[client_id]
                    except Exception as cleanup_error:
                        logger.error(f"Error removing model chunks for {client_id}: {str(cleanup_error)}")

                # Update connection state
                if client_id in self.connection_states:
                    try:
                        self.connection_states[client_id]['transfer_state'] = None
                    except Exception as state_error:
                        logger.error(f"Error updating connection state for {client_id}: {str(state_error)}")
                
                logger.info(f"Cleaned up failed transfer for client {client_id}")
            
        except Exception as e:
            logger.error(f"Error in cleanup process for {client_id}: {str(e)}")
        finally:
            # Ensure memory is freed
            try:
                if client_id in self.model_chunks:
                    self.model_chunks[client_id] = None
                import gc
                gc.collect()
            except Exception as gc_error:
                logger.error(f"Error during final cleanup for {client_id}: {str(gc_error)}")

    def handle_client_message(self, client_socket, client_id, message):
        """Handle a single message from a client."""
        try:
            message_type = message.get('type')
            payload = message.get('payload', {})
            
            # Handle registration first
            if message_type == 'register':
                capabilities = payload.get('capabilities', {})
                client_type = payload.get('client_type', 'unknown')
                
                with self.client_lock:
                    self.clients[client_id].update({
                        'capabilities': capabilities,
                        'client_type': client_type,
                        'registered': True
                    })
                
                # Send registration acknowledgment
                registration_response = {
                    'type': 'registration_response',
                    'status': 'success',
                    'client_id': client_id,
                    'config': {
                        'heartbeat_interval': SERVER_CONFIG['heartbeat_interval'],
                        'timeout': SERVER_CONFIG['socket_timeout']['default']
                    }
                }
                if not self._send_with_timeout(client_socket, registration_response):
                    raise Exception("Failed to send registration response")
                
                logger.info(f"Client {client_id} registered successfully")
                return

            # Verify client is registered before handling other messages
            if not self.clients[client_id].get('registered', False):
                self._send_error(client_socket, "Not registered", "Client must register first")
                raise Exception("Client attempted to send message before registration")

            # Handle heartbeat messages
            if message_type == 'heartbeat':
                self._handle_heartbeat(client_socket, client_id)
                return

            # Handle model updates
            if message_type in ('model_update', MessageType.MODEL_UPDATE.value):
                self._handle_model_update(client_socket, client_id, payload)
                return

            # Handle disconnect requests
            if message_type == 'disconnect':
                logger.info(f"Client {client_id} requested disconnect")
                raise Exception("Client requested disconnect")

            # Handle unknown message types
            logger.warning(f"Unknown message type from {client_id}: {message_type}")
            self._send_error(client_socket, "Unknown message type", f"Message type {message_type} not recognized")

        except Exception as e:
            logger.error(f"Error handling message from {client_id}: {str(e)}")
            raise

    def handle_client(self, client_socket, client_address, client_id, client_info):
        """
        Robust client handler:
        - configure socket
        - initialize client state
        - single main receive/dispatch loop with failure/timeouts tracking
        - delegates specialized work to helper methods
        - single cleanup path
        """
        logger.info("Starting client handler for %s from %s", client_id, client_address)

        MAX_CONSECUTIVE_TIMEOUTS = 3
        SOCKET_LARGE_TRANSFER_TIMEOUT = 300  # seconds for big transfers

        try:
            # --- Configure client socket ---
            if not self.configure_client_socket(client_socket):
                logger.error("Failed to configure socket for client %s", client_id)
                client_socket.close()
                return

            # --- Initialize client state atomically ---
            current_time = time.time()
            with self.client_lock:
                client_entry = self.clients.setdefault(client_id, {})
                client_entry.update({
                    "address": client_address,
                    "info": client_info,
                    "connected": True,
                    "last_seen": current_time,
                    "last_heartbeat": current_time,
                    "next_heartbeat": current_time + SERVER_CONFIG["heartbeat_interval"],
                    "consecutive_timeouts": 0,
                    "handler_active": True,
                    "message_count": client_entry.get("message_count", 0),
                    "socket": client_socket,
                })
                # keep socket reference and initialize connection state
                self.client_sockets[client_id] = client_socket
                self.connection_states[client_id] = {
                    "consecutive_timeouts": 0,
                    "last_message_time": current_time,
                    "active": True
                }

            # --- Main receive / dispatch loop ---
            while self.server_running and self.clients.get(client_id, {}).get("handler_active", True):
                try:
                    message = self._receive_with_timeout(client_socket)

                    # No message received (timeout or empty payload)
                    if not message:
                        state = self.connection_states.get(client_id)
                        if state is not None:
                            state["consecutive_timeouts"] = state.get("consecutive_timeouts", 0) + 1
                            logger.debug("No message from %s — consecutive_timeouts=%d", client_id, state["consecutive_timeouts"])
                            if state["consecutive_timeouts"] > MAX_CONSECUTIVE_TIMEOUTS:
                                logger.error("Client %s has timed out too many times", client_id)
                                break
                        continue

                    # Successful receive — reset timeout counter & update last seen
                    self.connection_states[client_id]["consecutive_timeouts"] = 0
                    with self.client_lock:
                        if client_id in self.clients:
                            self.clients[client_id]["last_seen"] = time.time()
                            self.clients[client_id]["message_count"] = self.clients[client_id].get("message_count", 0) + 1

                    # Ensure message is a dict-like structure
                    if not isinstance(message, dict):
                        logger.error("Malformed message from %s: expected dict, got %s", client_id, type(message))
                        self.send_error_response(client_socket, "Malformed message", "MALFORMED_MESSAGE")
                        continue

                    # Handle high-priority connection tests immediately
                    if message.get("type") == "connection_test":
                        try:
                            # reset timeouts
                            if client_id in self.connection_states:
                                self.connection_states[client_id]["consecutive_timeouts"] = 0

                            response = {
                                "type": "connection_test_response",
                                "timestamp": time.time(),
                                "server_time": time.time(),
                                "client_id": client_id
                            }
                            self._send_with_timeout(client_socket, response)
                            continue
                        except Exception as e:
                            logger.error("Failed to respond to connection_test from %s: %s", client_id, e)
                            break

                    message_type = message.get("type")
                    payload = message.get("payload", {})

                    logger.info("Received message type %s from client %s", message_type, client_id)

                    # --- Registration handling ---
                    if message_type == "register":
                        try:
                            capabilities = payload.get("capabilities", {})
                            client_type = payload.get("client_type", "unknown")
                            with self.client_lock:
                                self.clients[client_id].update({
                                    "capabilities": capabilities,
                                    "client_type": client_type,
                                    "registered": True
                                })

                            registration_response = {
                                "type": "registration_response",
                                "status": "success",
                                "client_id": client_id,
                                "config": {
                                    "heartbeat_interval": SERVER_CONFIG["heartbeat_interval"],
                                    "timeout": SERVER_CONFIG["socket_timeout"]["default"]
                                }
                            }
                            if not self._send_with_timeout(client_socket, registration_response):
                                logger.error("Failed to send registration response to %s", client_id)
                                raise RuntimeError("Failed to send registration response")
                            logger.info("Client %s registered successfully", client_id)
                            continue
                        except Exception as e:
                            logger.exception("Error during client registration for %s: %s", client_id, e)
                            self.send_error_response(client_socket, "Registration failed", str(e))
                            break

                    # Require registration for other messages
                    if not self.clients.get(client_id, {}).get("registered", False):
                        logger.error("Client %s attempted action before registration", client_id)
                        self._send_with_timeout(client_socket, {"type": "error", "payload": {"error": "Not registered"}})
                        break

                    # --- Dispatch by message type ---
                    if message_type in (MessageType.MODEL_UPDATE.value, "model_update"):
                        # delegate to helper that handles possible 'weights' direct payload
                        try:
                            start_time = time.time()
                            logger.info("[MODEL UPDATE] Received from %s", client_id)

                            # Validate client state and connection
                            if not self._validate_client_state(client_id, client_socket):
                                logger.error("[MODEL UPDATE] Client validation failed")
                                raise ValueError("Invalid client state")

                            metrics = payload.get("metrics", {})
                            round_no = payload.get("round")
                            total_chunks = payload.get("total_chunks", 0)
                            total_size = payload.get("total_size", 0)

                            # Validate payload
                            if not all(x is not None for x in [metrics, round_no]):
                                logger.error("[MODEL UPDATE] Missing required fields in payload")
                                raise ValueError("Invalid payload format")

                            initial_ack = {
                                "type": "model_update_ack",
                                "payload": {"status": "ok", "received_size": 0, "round": round_no}
                            }
                            self._send_with_timeout(client_socket, initial_ack)

                            # configure socket for large transfer (temporary)
                            with self.socket_lock:
                                client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8 * 1024 * 1024)
                                client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8 * 1024 * 1024)
                                client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                                client_socket.settimeout(SOCKET_LARGE_TRANSFER_TIMEOUT)

                            # If weights are included inline, process them
                            if "weights" in payload:
                                max_retries = 3
                                retry_delay = 1
                                last_error = None

                                for attempt in range(max_retries):
                                    try:
                                        logger.info(f"[MODEL UPDATE] Processing attempt {attempt + 1}/{max_retries}")
                                        
                                        # Get weights from payload
                                        serialized_weights = payload["weights"]
                                        
                                        # Log the received format
                                        logger.info(f"[MODEL UPDATE] Processing weights type: {type(serialized_weights)}")
                                        
                                        # Try to deserialize if string (support many encodings used by clients)
                                        if isinstance(serialized_weights, str):
                                            import base64
                                            import zlib
                                            import pickle
                                            import json
                                            import ast

                                            logger.info("[MODEL UPDATE] Received weights as string, attempting robust decode")
                                            weights = None
                                            last_exc = None

                                            # Step 1: try base64 decode -> yields bytes (or raise)
                                            try:
                                                decoded = base64.b64decode(serialized_weights)
                                                logger.debug("[MODEL UPDATE] Base64 decode successful, %d bytes", len(decoded))
                                            except Exception as e:
                                                # If not base64, treat the string as raw text
                                                logger.debug("[MODEL UPDATE] Base64 decode failed: %s", e)
                                                decoded = serialized_weights.encode('utf-8')

                                            # Step 2: try zlib decompress first (many clients compress), fall back to raw decoded bytes
                                            possible_bytes = None
                                            try:
                                                possible_bytes = zlib.decompress(decoded)
                                                logger.debug("[MODEL UPDATE] zlib decompression successful, %d bytes", len(possible_bytes))
                                            except Exception as decomp_err:
                                                logger.debug("[MODEL UPDATE] zlib.decompress failed or data not compressed: %s", decomp_err)
                                                possible_bytes = decoded

                                            # Step 3: try pickle.loads on the candidate bytes
                                            try:
                                                obj = pickle.loads(possible_bytes)
                                                logger.info("[MODEL UPDATE] pickle.loads successful, result type: %s", type(obj))
                                            except Exception as pick_err:
                                                logger.debug("[MODEL UPDATE] pickle.loads failed: %s", pick_err)
                                                obj = None
                                                last_exc = pick_err

                                            # Step 4: fallback to JSON decode of bytes/string
                                            if obj is None:
                                                try:
                                                    text = possible_bytes.decode('utf-8')
                                                except Exception:
                                                    try:
                                                        text = decoded.decode('utf-8')
                                                    except Exception:
                                                        text = None

                                                if text is not None:
                                                    try:
                                                        obj = json.loads(text)
                                                        logger.info("[MODEL UPDATE] JSON decode successful from text, result type: %s", type(obj))
                                                    except Exception as json_err:
                                                        logger.debug("[MODEL UPDATE] json.loads failed: %s", json_err)
                                                        # Try literal_eval for Python literal strings
                                                        try:
                                                            obj = ast.literal_eval(text)
                                                            logger.info("[MODEL UPDATE] ast.literal_eval successful, result type: %s", type(obj))
                                                        except Exception as lit_err:
                                                            logger.debug("[MODEL UPDATE] ast.literal_eval failed: %s", lit_err)
                                                            obj = None
                                                            last_exc = lit_err

                                            # Step 5: Normalize object to weights list/dict
                                            if isinstance(obj, dict) and 'weights' in obj:
                                                weights = obj['weights']
                                            elif isinstance(obj, (list, dict)):
                                                weights = obj
                                            elif isinstance(obj, str):
                                                # last ditch: try to parse the string as JSON or Python literal
                                                logger.debug("[MODEL UPDATE] obj is str (len=%d), trying JSON/ast attempts", len(obj))
                                                try:
                                                    weights = json.loads(obj)
                                                    logger.info("[MODEL UPDATE] Parsed weights from inner string JSON")
                                                except Exception:
                                                    try:
                                                        weights = ast.literal_eval(obj)
                                                        logger.info("[MODEL UPDATE] Parsed weights from inner string via ast.literal_eval")
                                                    except Exception as inner_err:
                                                        logger.debug("[MODEL UPDATE] Could not parse inner string payload: %s", inner_err)
                                                        # Try inner base64 -> decompress -> pickle
                                                        try:
                                                            inner_b = base64.b64decode(obj)
                                                            try:
                                                                inner_uncompressed = zlib.decompress(inner_b)
                                                            except Exception:
                                                                inner_uncompressed = inner_b
                                                            try:
                                                                weights = pickle.loads(inner_uncompressed)
                                                                logger.info("[MODEL UPDATE] Successfully decoded inner base64->(decompress)->pickle")
                                                            except Exception as inner_pick_err:
                                                                logger.debug("[MODEL UPDATE] inner pickle.loads failed: %s", inner_pick_err)
                                                                weights = obj
                                                        except Exception as inner_base_err:
                                                            logger.debug("[MODEL UPDATE] inner base64 decode failed: %s", inner_base_err)
                                                            weights = obj
                                            else:
                                                weights = obj
                                            if weights is None:
                                                logger.error("[MODEL UPDATE] Unable to decode weights; last error: %s", last_exc)
                                                raise ValueError(f"Failed to deserialize weights: {last_exc}")
                                            logger.info("[MODEL UPDATE] Finished robust deserialization, weights type: %s", type(weights))
                                        else:
                                            weights = serialized_weights

                                        # Extra unwrap: if we still have a string, the client may have
                                        # double-encoded the payload (e.g. client created a base64
                                        # string then protocol.send_model_update pickled+compressed
                                        # that string). Try a limited unwrap loop to recover nested data.
                                        try:
                                            if isinstance(weights, str):
                                                import base64 as _base64
                                                import zlib as _zlib
                                                import pickle as _pickle
                                                import json as _json
                                                unwrap_attempts = 0
                                                while isinstance(weights, str) and unwrap_attempts < 3:
                                                    unwrap_attempts += 1
                                                    logger.debug("[MODEL UPDATE] Unwrap attempt %d for nested encoded string", unwrap_attempts)
                                                    try:
                                                        inner_b = _base64.b64decode(weights)
                                                    except Exception as e:
                                                        logger.debug("[MODEL UPDATE] inner base64 decode failed: %s", e)
                                                        break
                                                    try:
                                                        inner_uncompressed = _zlib.decompress(inner_b)
                                                    except Exception:
                                                        inner_uncompressed = inner_b
                                                    try:
                                                        inner_obj = _pickle.loads(inner_uncompressed)
                                                        logger.info("[MODEL UPDATE] Unwrapped nested pickle on attempt %d, type=%s", unwrap_attempts, type(inner_obj))
                                                    except Exception as e:
                                                        # Try json fallback
                                                        try:
                                                            inner_text = inner_uncompressed.decode('utf-8')
                                                            inner_obj = _json.loads(inner_text)
                                                            logger.info("[MODEL UPDATE] Unwrapped nested JSON on attempt %d", unwrap_attempts)
                                                        except Exception as je:
                                                            logger.debug("[MODEL UPDATE] Nested unpack failed on attempt %d: %s", unwrap_attempts, je)
                                                            inner_obj = None
                                                    if inner_obj is None:
                                                        break
                                                    # If inner_obj contains weights key, extract; else use it
                                                    if isinstance(inner_obj, dict) and 'weights' in inner_obj:
                                                        weights = inner_obj['weights']
                                                    else:
                                                        weights = inner_obj
                                        except Exception:
                                            logger.debug("[MODEL UPDATE] Exception during nested unwrap, continuing")
                                        else:
                                            weights = serialized_weights
                                            
                                        # Final validation
                                        if not isinstance(weights, (list, dict)):
                                            logger.warning(f"[MODEL UPDATE] Invalid weights type after processing: {type(weights)}")
                                            raise ValueError("Weights must be list or dict after deserialization")
                                            
                                        # Store weights with proper locking
                                        with self.client_lock:
                                            # Log successful processing
                                            self.log(f"[MODEL UPDATE] Received and processed weights from client {client_id} for round {round_no}")
                                            logger.info(f"[MODEL UPDATE] Successfully processed weights from client {client_id}")
                                            
                                            # Send immediate acknowledgment
                                            ack_msg = {
                                                "type": "weights_received",
                                                "status": "success",
                                                "message": "Weights processed successfully",
                                                "round": round_no,
                                                "timestamp": time.time()
                                            }
                                            self._send_with_timeout(client_socket, ack_msg)
                                            
                                            self.client_weights[client_id] = {
                                                "weights": weights,  # Store original weights format
                                                "metrics": metrics,
                                                "round": round_no,
                                                "received_time": time.time()
                                            }
                                            
                                            # Send immediate acknowledgment to keep client informed
                                            ack_msg = {
                                                "type": "weights_received",
                                                "status": "success",
                                                "message": "Weights received and stored successfully",
                                                "round": round_no,
                                                "timestamp": time.time()
                                            }
                                            self._send_with_timeout(client_socket, ack_msg)
                                            
                                            # Check if we have enough clients for aggregation
                                            current_clients = len(self.client_weights)
                                            min_required = getattr(self.protocol_handler, "min_clients", 1)
                                            
                                            self.log(f"[AGGREGATION] Have {current_clients}/{min_required} client updates")
                                            logger.info(f"[AGGREGATION] Current updates: {current_clients}/{min_required}")
                                            
                                            if current_clients >= min_required:
                                                # Notify clients that aggregation is starting
                                                notify_msg = {
                                                    "type": "aggregation_starting",
                                                    "message": "Starting model aggregation",
                                                    "round": round_no,
                                                    "timestamp": time.time()
                                                }
                                                self._send_with_timeout(client_socket, notify_msg)
                                                
                                                self.log(f"[AGGREGATION] Starting with {current_clients} clients")
                                                logger.info(f"[AGGREGATION] Initiating with {current_clients} updates")
                                                self.aggregate_and_update()
                                            
                                        logger.info(f"[MODEL UPDATE] Successfully processed update from {client_id}")
                                        break
                                        
                                    except Exception as e:
                                        last_error = str(e)
                                        logger.warning(f"[MODEL UPDATE] Attempt {attempt + 1} failed: {last_error}")
                                        if attempt < max_retries - 1:
                                            time.sleep(retry_delay)
                                            continue
                                        raise ValueError(f"Failed to process update after {max_retries} attempts: {last_error}")

                                # Check if we have enough clients to aggregate
                                if len(self.client_weights) >= getattr(self.protocol_handler, "min_clients", float("inf")):
                                    self.aggregate_and_update()

                                # Send processed response to client
                                try:
                                    processed_response = {
                                        "type": "model_update_processed",
                                        "payload": {"status": "ok", "round": round_no, "process_time": time.time() - start_time}
                                    }
                                    with getattr(self, "client_send_locks", {}).get(client_id, threading.Lock()):
                                        sent_ok = self._send_with_retry(client_socket, processed_response, retries=5, delay=2.0, timeout=120)
                                        if sent_ok:
                                            logger.info("Processed model update from %s", client_id)
                                        else:
                                            logger.error("Failed to confirm processed model_update to %s", client_id)
                                except Exception as e:
                                    logger.exception("Error sending processed response to %s: %s", client_id, e)
                                    self.send_error_response(client_socket, f"Error sending response: {e}", "RESPONSE_ERROR")
                                    break
                            
                            # otherwise, client will send chunks (handled below by 'model_update_init' / 'model_chunk')
                            continue
                            
                        except Exception as e:
                            logger.exception("Unexpected error in model_update handler for %s: %s", client_id, e)
                            self._send_with_timeout(client_socket, {"type": MessageType.ERROR.value, "payload": {"error": str(e)}})
                            break

                    elif message_type == "model_update_init":
                        try:
                            total_chunks = payload.get("total_chunks", 0)
                            self.model_chunks[client_id] = {
                                "chunks": [None] * total_chunks,
                                "total_chunks": total_chunks,
                                "received_chunks": 0,
                                "total_size": payload.get("total_size", 0),
                                "metrics": payload.get("metrics", {}),
                                "model_info": payload.get("model_info", {}),
                                "start_time": time.time()
                            }
                            self._send_with_timeout(client_socket, {"type": "init_ack"})
                            logger.info("Initialized model transfer for %s: expecting %d chunks", client_id, total_chunks)
                            continue
                        except Exception as e:
                            logger.exception("Error initializing model transfer for %s: %s", client_id, e)
                            self.send_error_response(client_socket, str(e), "INIT_ERROR")
                            break

                    elif message_type in (MessageType.MODEL_CHUNK.value, "model_chunk"):
                        try:
                            chunk_data = payload["chunk"]
                            chunk_index = payload["index"]
                            total_chunks = payload["total"]
                            chunk_checksum = payload.get("checksum")

                            if client_id not in self.model_chunks:
                                raise ValueError("No active model transfer session")

                            # optional checksum verification
                            if chunk_checksum:
                                try:
                                    received_checksum = hashlib.sha256(chunk_data).hexdigest()
                                    if received_checksum != chunk_checksum:
                                        error_msg = f"Checksum mismatch for chunk {chunk_index}"
                                        logger.error(error_msg)
                                        self.send_error_response(client_socket, error_msg, "CHECKSUM_MISMATCH",
                                                                chunk_index=chunk_index, expected=chunk_checksum, received=received_checksum)
                                        continue
                                except Exception as e:
                                    logger.exception("Error verifying chunk checksum for %s: %s", client_id, e)
                                    self.send_error_response(client_socket, f"Chunk verification error: {e}", "CHUNK_VERIFICATION_ERROR")
                                    continue

                            # store and ack
                            chunk_state = self.model_chunks[client_id]
                            chunk_state["chunks"][chunk_index] = chunk_data
                            chunk_state["received_chunks"] += 1
                            received_count = chunk_state["received_chunks"]

                            progress = (received_count / total_chunks) * 100
                            transfer_time = time.time() - chunk_state["start_time"]
                            transfer_rate = (chunk_state.get("total_size", 0) / transfer_time) / (1024 * 1024) if transfer_time > 0 else 0

                            ack_response = {
                                "type": MessageType.MODEL_CHUNK_ACK.value,
                                "payload": {
                                    "status": "ok",
                                    "chunk_index": chunk_index,
                                    "received_count": received_count,
                                    "total_chunks": total_chunks,
                                    "progress": progress,
                                    "transfer_rate": transfer_rate
                                }
                            }
                            with getattr(self, "client_send_locks", {}).get(client_id, threading.Lock()):
                                self._send_with_retry(client_socket, ack_response)

                            logger.info("Received chunk %d/%d (%.1f%%) from %s @ %.2f MB/s", chunk_index + 1, total_chunks, progress, client_id, transfer_rate)

                            if received_count == total_chunks:
                                logger.info("All chunks received from %s — reconstructing", client_id)
                                try:
                                    self._process_complete_model(client_id, client_socket)
                                except Exception as e:
                                    logger.exception("Error processing complete model for %s: %s", client_id, e)
                                    self.send_error_response(client_socket, str(e), "PROCESSING_ERROR")
                            continue
                        except KeyError as e:
                            logger.error("Missing chunk fields from %s: %s", client_id, e)
                            self.send_error_response(client_socket, "Missing chunk fields", "MALFORMED_CHUNK")
                            continue
                        except Exception as e:
                            logger.exception("Error processing chunk from %s: %s", client_id, e)
                            self.send_error_response(client_socket, str(e), "CHUNK_PROCESSING_ERROR")
                            continue

                    elif message_type == "model_update_complete":
                        try:
                            if client_id not in self.model_chunks:
                                error_msg = "No active model transfer session"
                                logger.error("%s for client %s", error_msg, client_id)
                                self.send_error_response(client_socket, error_msg, "NO_ACTIVE_TRANSFER")
                                continue

                            client_chunks = self.model_chunks[client_id]
                            if client_chunks["received_chunks"] == client_chunks["total_chunks"]:
                                # combine chunks and parse weights
                                try:
                                    weights_bytes = b"".join(chunk for chunk in client_chunks["chunks"] if chunk is not None)
                                    # if chunks were sent as bytes of a JSON string
                                    weights_str = weights_bytes.decode("utf-8")
                                    weights = json.loads(weights_str)
                                    if not isinstance(weights, dict):
                                        raise ValueError("Invalid weights format")

                                    with self.client_lock:
                                        self.client_weights[client_id] = weights

                                    # clean up
                                    del self.model_chunks[client_id]

                                    self._send_with_timeout(client_socket, {
                                        "type": "model_update_response",
                                        "payload": {"status": "success", "message": "Model update processed successfully"}
                                    })
                                    logger.info("Successfully processed complete model update from %s", client_id)
                                except json.JSONDecodeError as je:
                                    logger.exception("Invalid JSON weights from %s: %s", client_id, je)
                                    self.send_error_response(client_socket, f"Invalid JSON format: {je}", "INVALID_JSON_FORMAT")
                                except Exception as e:
                                    logger.exception("Error processing model weights from %s: %s", client_id, e)
                                    self.send_error_response(client_socket, f"Error processing weights: {e}", "PROCESSING_ERROR")
                            else:
                                error_msg = f"Incomplete chunks received: got {client_chunks['received_chunks']}/{client_chunks['total_chunks']}"
                                logger.error("%s from %s", error_msg, client_id)
                                self.send_error_response(client_socket, error_msg, "INCOMPLETE_TRANSFER")
                            continue
                        except Exception as e:
                            logger.exception("Error handling model_update_complete from %s: %s", client_id, e)
                            self.send_error_response(client_socket, str(e), "UPDATE_PROCESSING_ERROR")
                            continue

                    elif message_type == "aggregation_request":
                        try:
                            metrics = payload.get("metrics", {})
                            round_no = payload.get("round")
                            logger.info("[AGGREGATION REQUEST] from %s round=%s", client_id, round_no)

                            with self.client_lock:
                                self.client_metrics[client_id] = {
                                    "metrics": metrics,
                                    "round": round_no,
                                    "timestamp": time.time()
                                }

                            response = {
                                "type": "aggregation_response",
                                "timestamp": time.time(),
                                "payload": {"status": "update_received"}
                            }

                            lock = getattr(self, "client_send_locks", {}).get(client_id)
                            try:
                                if lock:
                                    with lock:
                                        if not self._send_with_retry(client_socket, response):
                                            raise RuntimeError("Failed to send aggregation response")
                                else:
                                    if not self._send_with_retry(client_socket, response):
                                        raise RuntimeError("Failed to send aggregation response")
                                logger.info("Acknowledged aggregation_request from %s", client_id)
                            except Exception as send_err:
                                logger.exception("Failed to send aggregation_response to %s: %s", client_id, send_err)
                                # continue — not fatal to handler
                            continue
                        except Exception as e:
                            logger.exception("Error handling aggregation_request from %s: %s", client_id, e)
                            continue

                    elif message_type == "model_init":
                        try:
                            self.handle_model_init(client_id, payload, client_socket)
                        except Exception as e:
                            logger.exception("Error in handle_model_init for %s: %s", client_id, e)
                            self.send_error_response(client_socket, str(e), "MODEL_INIT_ERROR")
                        continue

                    elif message_type == "heartbeat":
                        # Update both 'last_seen' and 'last_heartbeat' so the monitor sees
                        # that the client is still alive. Also reset consecutive timeouts
                        # and refresh next_heartbeat to avoid race conditions between
                        # the handler and the monitor thread.
                        current_time = time.time()
                        with self.client_lock:
                            if client_id in self.clients:
                                client_entry = self.clients[client_id]
                                client_entry["last_seen"] = current_time
                                client_entry["last_heartbeat"] = current_time
                                client_entry["consecutive_timeouts"] = 0
                                # Ensure heartbeat_interval exists and compute next expected heartbeat
                                hb_interval = client_entry.get('heartbeat_interval', SERVER_CONFIG.get('heartbeat_interval', 30))
                                client_entry["next_heartbeat"] = current_time + hb_interval
                                client_entry["connected"] = True

                        heartbeat_response = {
                            "type": "heartbeat_response",
                            "timestamp": current_time,
                            "status": "ok"
                        }
                        try:
                            self._send_with_timeout(client_socket, heartbeat_response)
                        except Exception as e:
                            logger.debug("Failed sending heartbeat_response to %s: %s", client_id, e)
                        continue

                    elif message_type == "disconnect":
                        logger.info("Client %s requested disconnect", client_id)
                        break

                    else:
                        # Unknown message type
                        logger.warning("Unknown message type '%s' from %s", message_type, client_id)
                        self.send_error_response(client_socket, f"Unknown message type: {message_type}", "UNKNOWN_TYPE")
                        continue

                except socket.timeout:
                    logger.warning("Socket timeout for client %s", client_id)
                    # loop will continue and timeout counters are handled on empty message path
                    continue
                except Exception as e:
                    logger.exception("Unhandled error while handling client %s: %s", client_id, e)
                    break

        except Exception as e:
            logger.exception("Fatal error in client handler for %s: %s", client_id, e)

        finally:
            # --- Cleanup: single, idempotent cleanup path ---
            try:
                try:
                    client_socket.close()
                except Exception:
                    logger.debug("Socket already closed or error closing socket for %s", client_id)

                with self.client_lock:
                    if client_id in self.clients:
                        self.clients[client_id]["connected"] = False
                        self.clients[client_id]["handler_active"] = False

                    if client_id in self.connection_states:
                        self.connection_states[client_id]["active"] = False

                    if client_id in self.client_sockets:
                        del self.client_sockets[client_id]

                logger.info("Client %s handler cleanup completed", client_id)
            except Exception as e:
                logger.exception("Error during cleanup for client %s: %s", client_id, e)
            finally:
                logger.info("Client %s handler terminated", client_id)
                # UI update or external notifier (if present)
                try:
                    # If this is a GUI, schedule an update; guard attribute existence
                    if hasattr(self, "root") and hasattr(self, "update_client_list"):
                        self.root.after(0, self.update_client_list)
                except Exception:
                    # not critical
                    pass


    def stop_server(self):
        """Stop the server and clean up resources."""
        if not self.server_running:
            return
            
        try:
            # Acquire all necessary locks to prevent race conditions
            with self.client_lock:
                with self.socket_lock:
                    with self.session_lock:
                        # Update state
                        self.server_running = False
                        self.server_button.configure(text="Start Server")
                        self.status_var.set("Server Status: Stopped")
                        
                        # Close all client connections
            with self.client_lock:
                for client_id, client_info in list(self.clients.items()):
                    try:
                        if isinstance(client_info, dict) and 'socket' in client_info:
                            client_info['socket'].close()
                    except Exception as e:
                        logger.warning(f"Error closing client socket: {str(e)}")
            
            # Clean up all client-related data structures
            with self.client_lock:
                # Clear client tracking structures
                self.clients.clear()
                self.client_weights.clear()
                self.client_send_locks.clear()
                self.connection_states.clear()
                self.client_metrics.clear()
                self.active_clients.clear()
                
                # Clear model chunks with proper memory cleanup
                for client_id in list(self.model_chunks.keys()):
                    if 'chunks' in self.model_chunks[client_id]:
                        self.model_chunks[client_id]['chunks'] = None
                self.model_chunks.clear()
                
            # Reset counters and states
            self.received_models_count = 0
            self.current_round = 0
            self.training_active = False
            
            # Force garbage collection
            import gc
            gc.collect()
            
            # Close server socket
            if self.server_socket:
                try:
                    self.server_socket.close()
                except:
                    pass
                self.server_socket = None
            
            # Clean up protocol handler
            if hasattr(self, 'protocol_handler') and self.protocol_handler:
                try:
                    with self.session_lock:
                        self.protocol_handler.cleanup()
                except AttributeError:
                    logger.warning("Protocol handler cleanup skipped - missing attributes")
                finally:
                    self.protocol_handler = None
            
            # Clear client list with proper locking
            with self.client_lock:
                self.clients.clear()
                self.client_weights.clear()
                self.update_client_list()
            
            self.log("Server stopped successfully", "info")
            logger.info("Server stopped successfully")
            
        except Exception as e:
            error_msg = f"Error stopping server: {str(e)}"
            logger.error(error_msg)
            tk.messagebox.showerror("Error", error_msg)
        finally:
            # Ensure critical resources are cleaned up even if error occurs
            try:
                if hasattr(self, 'server_socket') and self.server_socket:
                    self.server_socket.close()
                    self.server_socket = None
                
                if hasattr(self, 'protocol_handler') and self.protocol_handler:
                    self.protocol_handler.cleanup()
                    self.protocol_handler = None
                    
                # Force final garbage collection
                import gc
                gc.collect()
                
            except Exception as cleanup_error:
                logger.error(f"Error during final cleanup: {str(cleanup_error)}")
                # Don't show another error dialog to avoid overwhelming user
        
    def run_server(self):
        """Main server loop - runs in separate thread."""
        logger.info("Server thread started")
        
        try:
            while self.server_running:
                try:
                    # Accept new client connections with timeout
                    try:
                        client_socket, address = self.server_socket.accept()
                        logger.info(f"New connection from {address}")
                        # Handle client connection in a new thread
                        threading.Thread(
                            target=self.handle_client_connection,
                            args=(client_socket,),
                            daemon=True
                        ).start()
                    except socket.timeout:
                        continue
                    except socket.error as e:
                        if self.server_running:
                            logger.error(f"Accept error: {str(e)}")
                        continue
                        
                except Exception as e:
                    if self.server_running:
                        logger.error(f"Error in server loop: {str(e)}")
                    continue
                        
        except Exception as e:
            logger.error(f"Critical server error: {str(e)}")
            self.root.after(0, self.stop_server)  # Stop server on main thread
        
        logger.info("Server thread stopped")
        
    def log(self, message, tag=None):
        """Add a message to the log display with optional color tag."""
        try:
            timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
            if tag:
                self.log_text.insert(tk.END, f"[{timestamp}] ", "")
                self.log_text.insert(tk.END, f"{message}\n", tag)
            else:
                self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
            self.log_text.see(tk.END)  # Auto-scroll to the latest message
            self.log_text.see(tk.END)  # Scroll to bottom
            self.root.update_idletasks()  # Update GUI
        except Exception as e:
            logger.error(f"Error writing to log: {str(e)}")
        
    def update_client_list(self):
        """Update the client list display."""
        try:
            self.client_list.delete(0, tk.END)
            # Use server-side client registry (self.clients) as authoritative source for sockets/info
            for client_id, client_data in self.clients.items():
                try:
                    status = "Active" if client_data.get('connected', True) else "Disconnected"
                    info = client_data.get('info', {}) or {}
                    samples = info.get('data_size', info.get('size', 'Unknown'))
                    addr = client_data.get('address', 'Unknown')
                    self.client_list.insert(tk.END,
                        f"{client_id}: {addr} - {status} - {samples} samples")
                except Exception:
                    # Fallback display when client_data shape is unexpected
                    self.client_list.insert(tk.END, f"{client_id}: (invalid client data)")
            self.root.update_idletasks()  # Update GUI
        except Exception as e:
            logger.error(f"Error updating client list: {str(e)}")
            
    def monitor_client_connections(self):
        """Monitor client connections and handle disconnections."""
        while self.server_running:
            try:
                current_time = time.time()
                disconnected_clients = []
                
                # Check each client's heartbeat with better connection validation
                with self.client_lock:
                    for client_id, client_data in list(self.clients.items()):
                        try:
                            # Determine last heartbeat (fallback to protocol handler if present)
                            last_hb = client_data.get('last_heartbeat')
                            if last_hb is None and self.protocol_handler and client_id in self.protocol_handler.clients:
                                last_hb = self.protocol_handler.clients[client_id].get('last_heartbeat')

                            # Allow a larger grace period before removing clients to avoid transient drops
                            if last_hb is not None and current_time - last_hb > SERVER_CONFIG['heartbeat_interval'] * 6:
                                logger.info(f"Client {client_id} heartbeat timeout")
                                disconnected_clients.append(client_id)
                                continue

                            # Validate socket connection if available
                            sock = client_data.get('socket')
                            if not sock:
                                logger.warning(f"Client {client_id} has no socket stored; marking disconnected")
                                disconnected_clients.append(client_id)
                                continue

                            try:
                                error_code = sock.getsockopt(socket.SOL_SOCKET, socket.SO_ERROR)
                                if error_code != 0:
                                    raise socket.error(f"Socket error: {error_code}")
                            except (socket.error, Exception) as e:
                                logger.warning(f"Client {client_id} socket validation failed: {str(e)}")
                                disconnected_clients.append(client_id)
                        
                        except Exception as client_error:
                            logger.error(f"Error checking client {client_id}: {str(client_error)}")
                            disconnected_clients.append(client_id)
                    
                    # Remove disconnected clients (signal handler to stop first, then wait)
                    for client_id in disconnected_clients:
                        logger.info(f"Removing disconnected client {client_id}")
                        try:
                            client_socket = None
                            # Signal handler to stop (set handler_active False) so handler loop exits
                            with self.client_lock:
                                if client_id in self.clients:
                                    try:
                                        self.clients[client_id]['handler_active'] = False
                                    except Exception:
                                        pass
                                if client_id in self.connection_states:
                                    try:
                                        self.connection_states[client_id]['active'] = False
                                    except Exception:
                                        pass
                                # Grab socket reference for shutdown
                                if client_id in self.clients:
                                    client_socket = self.clients[client_id].get('socket')

                            # If there's a socket, attempt a graceful shutdown so other
                            # threads receive EOF instead of hitting an invalid FD.
                            if client_socket:
                                try:
                                    try:
                                        client_socket.shutdown(socket.SHUT_RDWR)
                                    except Exception:
                                        pass
                                except Exception:
                                    pass

                                # Remove any per-socket lock from the protocol handler early
                                try:
                                    fileno = client_socket.fileno()
                                    if hasattr(self, 'protocol_handler') and hasattr(self.protocol_handler, '_socket_locks'):
                                        with self.protocol_handler._socket_locks_lock:
                                            if fileno in self.protocol_handler._socket_locks:
                                                del self.protocol_handler._socket_locks[fileno]
                                except Exception:
                                    pass

                            # Wait briefly for the handler thread to observe handler_active=False and exit
                            wait_start = time.time()
                            wait_timeout = 2.0  # seconds
                            while time.time() - wait_start < wait_timeout:
                                with self.client_lock:
                                    # Handler should clear its socket entry on exit; check connection_states or client_sockets
                                    conn_active = self.connection_states.get(client_id, {}).get('active', False)
                                    has_socket = client_id in self.client_sockets
                                if not conn_active or not has_socket:
                                    break
                                time.sleep(0.05)

                            # Now it's safer to close socket if still present
                            if client_socket:
                                try:
                                    client_socket.close()
                                except Exception:
                                    pass

                            # Finally remove client entry from server registry
                            with self.client_lock:
                                try:
                                    if client_id in self.clients:
                                        del self.clients[client_id]
                                except Exception:
                                    pass

                            # Also remove from protocol handler if present
                            if self.protocol_handler and client_id in self.protocol_handler.clients:
                                try:
                                    del self.protocol_handler.clients[client_id]
                                except Exception:
                                    pass

                            if client_id in self.client_weights:
                                del self.client_weights[client_id]

                            self.root.after(0, self.update_client_list)
                            self.root.after(0, lambda cid=client_id: self.log(f"Client {cid} disconnected"))
                            logger.info(f"Client {client_id} removed from tracking")
                        except Exception as e:
                            logger.error(f"Error removing client {client_id}: {str(e)}")
                
                # Check if we have enough active clients (server-side registry)
                active_clients = len(self.clients)
                
                if active_clients >= TRAINING_CONFIG['min_clients']:
                    if not self.training_active:
                        self.log(f"[TRAINING] Sufficient clients ({active_clients}) connected. Ready for training.")
                        logger.info(f"[TRAINING] Ready to start with {active_clients} clients")
                else:
                    if self.training_active:
                        self.log(f"[TRAINING] Insufficient clients ({active_clients}). Training will continue with available clients.")
                        logger.info(f"[TRAINING] Continuing with {active_clients} clients")
                            
            except Exception as e:
                logger.error(f"Error in monitor_client_connections: {str(e)}")
                
            # Sleep before next check
            time.sleep(SERVER_CONFIG['heartbeat_interval'])
        
    def _start_client_monitoring(self, client_id):
        """Start monitoring threads for client connection health."""
        def monitor_heartbeats():
            while self.running and client_id in self.clients:
                try:
                    with self.server_lock:
                        if client_id not in self.clients:
                            break
                            
                        client = self.clients[client_id]
                        current_time = time.time()
                        
                        # Check if heartbeat is overdue
                        if current_time - client['last_heartbeat'] > self.SERVER_CONFIG['heartbeat_interval'] * 2:
                            client['consecutive_timeouts'] += 1
                            logger.warning(f"Missed heartbeat from client {client_id}")
                            
                            if client['consecutive_timeouts'] >= 3:
                                logger.error(f"Client {client_id} considered disconnected")
                                self._handle_client_disconnect(client_id)
                                break
                                
                        # Send heartbeat check if needed
                        if current_time >= client['next_heartbeat']:
                            self._send_heartbeat_check(client_id)
                            client['next_heartbeat'] = current_time + self.SERVER_CONFIG['heartbeat_interval']
                            
                except Exception as e:
                    logger.error(f"Error in heartbeat monitor for client {client_id}: {str(e)}")
                    
                time.sleep(1)  # Check every second
                
        def monitor_transfer_stats():
            while self.running and client_id in self.clients:
                try:
                    with self.server_lock:
                        if client_id not in self.clients:
                            break
                            
                        # Update transfer statistics
                        stats = self.clients[client_id]['transfer_stats']
                        current_speed = (stats['bytes_received'] + stats['bytes_sent']) / 1024 / 1024  # MB/s
                        stats['last_transfer_speed'] = current_speed
                        stats['peak_transfer_speed'] = max(stats['peak_transfer_speed'], current_speed)
                        
                except Exception as e:
                    logger.error(f"Error updating transfer stats for client {client_id}: {str(e)}")
                    
                time.sleep(5)  # Update every 5 seconds
                
        # Start monitoring threads
        threading.Thread(target=monitor_heartbeats, daemon=True).start()
        threading.Thread(target=monitor_transfer_stats, daemon=True).start()
        
    def _handle_client_disconnect(self, client_id):
        """Handle client disconnection with cleanup and reconnection support."""
        try:
            with self.server_lock:
                if client_id not in self.clients:
                    return
                    
                client = self.clients[client_id]
                client['connected'] = False
                client['client_state'] = 'disconnected'
                
                # Close socket
                try:
                    client['socket'].close()
                except:
                    pass
                    
                # Clean up resources
                if client_id in self.client_buffers:
                    self.client_buffers[client_id].clear()
                    
                # Update metrics
                self.performance_metrics['active_connections'] -= 1
                if client_id in self.performance_metrics['connection_uptime']:
                    uptime = time.time() - self.performance_metrics['connection_uptime'][client_id]
                    logger.info(f"Client {client_id} disconnected after {uptime:.1f} seconds")
                    
                # Attempt reconnection if configured
                if client['reconnection_attempts'] < self.SERVER_CONFIG['max_reconnect_attempts']:
                    client['reconnection_attempts'] += 1
                    threading.Thread(target=self._attempt_client_reconnection, 
                                  args=(client_id,), 
                                  daemon=True).start()
                else:
                    # Clean up client state completely
                    del self.clients[client_id]
                    if client_id in self.client_locks:
                        del self.client_locks[client_id]
                    if client_id in self.transfer_locks:
                        del self.transfer_locks[client_id]
                    if client_id in self.client_buffers:
                        del self.client_buffers[client_id]
                        
                # Update GUI
                self.root.after(0, self.update_client_list)
                self.log(f"Client {client_id} disconnected")
                
        except Exception as e:
            logger.error(f"Error handling disconnect for client {client_id}: {str(e)}")
            
    def _attempt_client_reconnection(self, client_id):
        """Attempt to reconnect to a disconnected client."""
        try:
            with self.server_lock:
                if client_id not in self.clients:
                    return
                    
                client = self.clients[client_id]
                attempt = client['reconnection_attempts']
                
                logger.info(f"Attempting reconnection for client {client_id} (attempt {attempt})")
                
                # Exponential backoff
                wait_time = min(30, 2 ** attempt)
                time.sleep(wait_time)
                
                # Create new socket
                new_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                if not self.configure_client_socket(new_socket):
                    raise Exception("Failed to configure reconnection socket")
                    
                # Try to connect
                try:
                    new_socket.connect(client['address'])
                except:
                    new_socket.close()
                    raise Exception("Connection attempt failed")
                    
                # Update client state with new socket
                client['socket'] = new_socket
                client['connected'] = True
                client['client_state'] = 'reconnected'
                client['last_seen'] = time.time()
                client['last_heartbeat'] = time.time()
                client['consecutive_timeouts'] = 0
                
                # Start monitoring again
                self._start_client_monitoring(client_id)
                
                logger.info(f"Successfully reconnected to client {client_id}")
                self.log(f"Reconnected to client {client_id}")
                self.root.after(0, self.update_client_list)
                
        except Exception as e:
            logger.error(f"Reconnection attempt failed for client {client_id}: {str(e)}")
            self._handle_client_disconnect(client_id)  # Will try again if attempts remain
            
    def _send_heartbeat_check(self, client_id):
        """Send a heartbeat check to verify client connection."""
        try:
            with self.server_lock:
                if client_id not in self.clients:
                    return
                    
                client = self.clients[client_id]
                if not client['connected']:
                    return
                    
                # Prepare heartbeat message
                heartbeat = {
                    'type': 'heartbeat_check',
                    'timestamp': time.time(),
                    'client_id': client_id,
                    'server_time': time.time()
                }
                
                # Send with timeout
                client['socket'].settimeout(5)  # Short timeout for heartbeat
                try:
                    self.protocol_handler.send_message(client['socket'], heartbeat)
                except Exception as e:
                    logger.warning(f"Failed to send heartbeat to client {client_id}: {str(e)}")
                    client['consecutive_timeouts'] += 1
                finally:
                    client['socket'].settimeout(self.SERVER_CONFIG['socket_timeout'])
                    
        except Exception as e:
            logger.error(f"Error in heartbeat check for client {client_id}: {str(e)}")
            
    # End of check_client_heartbeats method
    
    def _handle_client_request(self, client_socket, address, client_id, client_info):
        """Internal method to handle a client's request."""
        with self.server_lock:
            current_time = time.time()
            self.clients[client_id] = {
                'socket': client_socket,
                'address': address,
                'info': client_info,
                'last_seen': current_time,
                'connected': True,
                'last_heartbeat': current_time,
                'heartbeat_interval': self.SERVER_CONFIG['heartbeat_interval'],
                'next_heartbeat': current_time + self.SERVER_CONFIG['heartbeat_interval'],
                'consecutive_timeouts': 0,
                'message_count': 0,
                'client_state': 'connected',
                'transfer_stats': {
                    'bytes_sent': 0,
                    'bytes_received': 0,
                    'last_transfer_speed': 0.0,
                    'peak_transfer_speed': 0.0,
                    'failed_transfers': 0,
                    'successful_transfers': 0
                },
                'error_history': [],
                'reconnection_attempts': 0,
                'buffer_size': 0,
                'last_model_update': None,
                'training_progress': 0.0
            }
            
            try:
                # Initialize thread-safe buffers and locks
                self.client_buffers[client_id] = []
                self.client_locks[client_id] = threading.Lock()
                self.transfer_locks[client_id] = threading.Lock()
                    
                # Start monitoring tasks
                self._start_client_monitoring(client_id)
                
                # Initialize model chunks storage for this client
                self.model_chunks[client_id] = {'chunks': [], 'total_chunks': 0, 'received_chunks': 0}
                
                # Main client communication loop with enhanced error handling
                consecutive_errors = 0
                max_errors = 3
            
                # Send initial connection confirmation with retry
                welcome_message = {
                    'type': 'welcome',
                    'client_id': client_id,
                    'timestamp': time.time(),
                    'config': {
                        'heartbeat_interval': SERVER_CONFIG.get('heartbeat_interval', 30),
                        'timeout': SERVER_CONFIG.get('timeout', 60)
                    }
                }
                if not self._send_with_retry(client_socket, welcome_message, retries=3, delay=0.5, timeout=10):
                    logger.error(f"Failed to send welcome message to client {client_id} after retries")
                    return

                # Initialize heartbeat state
                last_heartbeat_time = time.time()
                heartbeat_interval = SERVER_CONFIG.get('heartbeat_interval', 30)

                while self.server_running and client_id in self.clients:
                    try:
                        message = self._receive_with_timeout(client_socket, timeout=30)
                        if not message:
                            consecutive_errors += 1
                            if consecutive_errors >= max_errors:
                                self.log(f"Client {client_id} timed out after {max_errors} attempts")
                                break
                            continue
                        
                        # Reset error counter on successful message
                        consecutive_errors = 0
                        
                        # Update client state
                        with self.client_lock:
                            if client_id in self.clients:
                                self.clients[client_id]['last_seen'] = time.time()
                                self.clients[client_id]['message_count'] += 1
                        
                        if message.get('type') == 'heartbeat':
                            # Process heartbeat with connection verification
                            with self.client_lock:
                                if client_id in self.clients:
                                    current_time = time.time()
                                    client_state = self.clients[client_id]
                                    client_state['last_heartbeat'] = current_time
                                    client_state['last_seen'] = current_time
                                    client_state['connected'] = True
                                    client_state['consecutive_timeouts'] = 0
                                    client_state['next_heartbeat'] = current_time + client_state['heartbeat_interval']
                                    client_state['client_state'] = 'active'
                                    
                                    # Send heartbeat response
                                    response = {
                                        'type': 'heartbeat_response',
                                        'timestamp': current_time,
                                        'server_time': current_time,
                                        'client_id': client_id,
                                        'status': 'ok',
                                        'message_count': client_state['message_count'],
                                        'next_heartbeat': client_state['next_heartbeat']
                                    }
                                    if not self._send_with_timeout(client_socket, response, timeout=5):
                                        logger.error(f"Failed to send heartbeat response to {client_id}")
                                        break
                    
                        elif message.get('type') == 'training_results':
                            # Process training results with optimized handling
                            ack = {
                                'type': 'model_update_ack',
                                'payload': {'status': 'received'}
                            }
                            if not self._send_with_timeout(client_socket, ack):
                                break
                            
                            # Process weights asynchronously
                            weights = np.array(message['weights'])
                            metrics = message.get('metrics', {})
                            round_num = message.get('round', 0)
                            
                            with self.client_lock:
                                self.client_weights[client_id] = weights
                            
                            # Log transfer stats
                            transfer_stats = metrics.get('weights_info', {})
                            stats_msg = (
                                f"Received weights from {client_id} for round {round_num}\n"
                                f"Size: {transfer_stats.get('original_size', 0)/1024/1024:.2f}MB "
                                f"(Compressed: {transfer_stats.get('compressed_size', 0)/1024/1024:.2f}MB)"
                            )
                            self.root.after(0, lambda: self.log(stats_msg))
                            logger.info(f"Client {client_id} training results: {metrics}")
                            
                            # Send back training continuation message
                            response = {
                                'type': 'training_update',
                                'continue_training': True,
                                'current_round': round_num + 1
                            }
                            if not self._send_with_timeout(client_socket, response):
                                break
                        
                        elif message.get('type') == 'disconnect':
                            self.root.after(0, lambda: self.log(f"Client {client_id} requested disconnect"))
                            break
                        
                    except (socket.timeout, socket.error) as e:
                        self.log(f"Socket error with client {client_id}: {str(e)}")
                        break
                    
                    except Exception as e:
                        logger.error(f"Error handling client {client_id}: {str(e)}")
                        break

            except Exception as e:
                logger.error(f"Error in main client loop for {client_id}: {str(e)}")
                
            finally:
                try:
                    # Clean up client connection
                    client_socket.close()
                
                    # Remove client from both states
                    with self.client_lock:
                        if client_id in self.protocol_handler.clients:
                            del self.protocol_handler.clients[client_id]
                        if client_id in self.clients:
                            del self.clients[client_id]
                        if client_id in self.client_weights:
                            del self.client_weights[client_id]
                        
                        self.root.after(0, self.update_client_list)
                        self.root.after(0, lambda: self.log(f"Client {client_id} disconnected"))
                except Exception as e:
                    logger.error(f"Error in cleanup for client {client_id}: {str(e)}")

    def aggregate_and_update(self):
        """Aggregate weights from all clients and update the global model."""
        try:
            self.log("[AGGREGATION] Starting weight aggregation process")
            logger.info("[AGGREGATION] Beginning weight aggregation")
            
            with self.client_lock:
                if not self.client_weights:
                    logger.warning("[AGGREGATION] No client weights available")
                    self.log("[AGGREGATION] No client weights available")
                    return
                
                num_clients = len(self.client_weights)
                self.log(f"[AGGREGATION] Starting aggregation with {num_clients} clients")
                logger.info(f"[AGGREGATION] Beginning aggregation process with {num_clients} clients")
                
                # Notify all connected clients about aggregation start
                notify_msg = {
                    "type": "aggregation_progress",
                    "status": "started",
                    "num_clients": num_clients,
                    "round": self.current_round,
                    "timestamp": time.time()
                }
                self.broadcast_to_clients(notify_msg)
                
                # Process received weights
                if len(self.client_weights) == 1:
                    self.log("[AGGREGATION] Single client update - using weights directly")
                    logger.info("[AGGREGATION] Using single client weights")
                    
                    client_id, client_data = next(iter(self.client_weights.items()))
                    weights = client_data["weights"]
                    
                    # Convert to list format if received as dict
                    if isinstance(weights, dict):
                        weights_list = [value for key, value in sorted(weights.items())]
                    else:
                        weights_list = weights
                        
                    self.log("[AGGREGATION] Weights processed successfully")
                    aggregated_weights = [weights_list]
                else:
                    # Aggregate weights using FedAvg for multiple clients
                    self.log("[AGGREGATION] Computing aggregated model")
                    logger.info("[AGGREGATION] Computing weighted average of client models")
                    
                    # Process all client weights to ensure consistent format
                    processed_weights = {}
                    for cid, data in self.client_weights.items():
                        if isinstance(data["weights"], dict):
                            weights_list = [value for key, value in sorted(data["weights"].items())]
                        else:
                            weights_list = data["weights"]
                        processed_weights[cid] = {
                            "weights": weights_list,
                            "metrics": data["metrics"],
                            "round": data["round"]
                        }
                    
                    aggregated_weights = self.protocol_handler.aggregator.aggregate_weights(
                        weights_list=processed_weights,
                        round_number=self.current_round
                    )
                
                # Update global model with aggregated weights
                self.model.set_weights(aggregated_weights[0])  # First element contains weights
                
                # Update round counter
                self.current_round += 1
                self.progress_var.set(f"Round: {self.current_round}/{self.max_rounds}")
                
                # Save intermediate model after each round
                self.save_model(is_final=False)
                self.log(f"Round {self.current_round} complete. Model checkpoint saved.")
                
                # Clear weights buffer
                self.client_weights.clear()
                
                # Notify all clients about the new global model
                self.broadcast_global_model()
                
                # Save final model if training complete
                if self.current_round >= self.max_rounds:
                    self.save_model(is_final=True)
                    self.log("Training complete! Final model saved.")
                    self.training_active = False
                    
        except Exception as e:
            error_msg = f"Error in aggregation: {str(e)}"
            self.log(error_msg)
            logger.error(error_msg)
            
    def broadcast_to_clients(self, message):
        """Broadcast a message to all connected clients."""
        with self.client_lock:
            for client_id, client_info in self.clients.items():
                try:
                    client_socket = client_info.get('socket')
                    if client_socket and client_info.get('connected', False):
                        self._send_with_timeout(client_socket, message)
                        logger.debug(f"Broadcast message sent to client {client_id}")
                except Exception as e:
                    logger.error(f"Failed to broadcast to client {client_id}: {str(e)}")
                    
    def broadcast_global_model(self):
        """Broadcast the updated global model to all active clients."""
        logger.info("[MODEL] Broadcasting updated global model to all clients")
        self.log("[MODEL] Starting global model distribution")
        
        try:
            # Prepare global model weights for distribution
            with self.model_lock:
                current_weights = self.model.get_weights()
                
            self.log(f"[MODEL] Preparing weights for round {self.current_round}")
            update_message = {
                'type': "global_model_update",
                'payload': {
                    'weights': current_weights,
                    'round': self.current_round
                },
                'timestamp': time.time()
            }
            # Securely serialize the global model
            try:
                with self.model_lock:
                    weights = self.model.get_weights()
                    model_bytes, signature = self.serializer.serialize_model_weights(weights)
            except Exception as e:
                logger.error(f"Failed to serialize model: {str(e)}")
                return

            total_size = len(model_bytes)
            chunk_size = SERVER_CONFIG['chunk_size']
            total_chunks = (total_size + chunk_size - 1) // chunk_size
            
            # Split model into chunks
            chunks = [model_bytes[i:i + chunk_size] for i in range(0, total_size, chunk_size)]
            
            # Send to each active client
            with self.client_lock:
                active_clients = self.active_clients.copy()
            
            for client_id in active_clients:
                if client_id not in self.clients:
                    continue
                    
                client_socket = self.clients[client_id]
                try:
                    # Send model update notification
                    update_message = {
                        'type': MessageType.MODEL_UPDATE.value,
                        'payload': {
                            'total_chunks': total_chunks,
                            'total_size': total_size,
                            'round': self.current_round
                        }
                    }
                    
                    with self.client_send_locks.get(client_id, threading.Lock()):
                        # Configure socket for large transfers
                        with self.socket_lock:
                            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8388608)
                            client_socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8388608)
                            client_socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                            client_socket.settimeout(300)
                            
                        self._send_with_retry(client_socket, update_message)
                        
                        # Send model chunks and signature with acknowledgment
                        chunks_to_send = chunks + [signature]  # Add signature as final chunk
                        for i, chunk in enumerate(chunks_to_send):
                            chunk_message = {
                                'type': MessageType.MODEL_CHUNK.value,
                                'payload': {
                                    'chunk_index': i,
                                    'chunk_data': chunk,
                                    'round': self.current_round,
                                    'is_signature': i == len(chunks_to_send) - 1
                                }
                            }
                            self._send_with_retry(client_socket, chunk_message)
                            
                        logger.info(f"Successfully sent global model to client {client_id}")
                        
                except Exception as e:
                    logger.error(f"Failed to send global model to client {client_id}: {str(e)}")
                    # Mark client as inactive
                    with self.client_lock:
                        self.active_clients.discard(client_id)
                    
        except Exception as e:
            logger.error(f"Error broadcasting global model: {str(e)}")
            # Trigger error recovery if needed
        
    def save_model(self, is_final=False):
        """Save the current model state."""
        try:
            # Create models directory in experiment folder if it doesn't exist
            models_dir = os.path.join(self.exp_dir, "models")
            os.makedirs(models_dir, exist_ok=True)
            
            # Generate filename based on whether it's final or intermediate
            if is_final:
                model_name = "final_model"
                weights_name = "final_weights"
            else:
                model_name = f"model_round_{self.current_round}"
                weights_name = f"weights_round_{self.current_round}"
            
            # Save full model (architecture + weights)
            model_path = os.path.join(models_dir, f"{model_name}.keras")
            self.model.model.save(model_path)
            
            # Save weights separately for easier loading
            weights_path = os.path.join(models_dir, f"{weights_name}.h5")
            self.model.model.save_weights(weights_path)
            
            # Save model configuration
            config_path = os.path.join(models_dir, f"{model_name}_config.json")
            config = {
                'input_dim': self.model.input_dim,
                'channels': self.model.channels,
                'latent_dim': self.model.latent_dim,
                'training_round': self.current_round,
                'max_rounds': self.max_rounds,
                'timestamp': datetime.now().strftime("%Y%m%d_%H%M%S")
            }
            with open(config_path, 'w') as f:
                json.dump(config, f, indent=4)
            
            if is_final:
                self.log(f"Final model and weights saved in {models_dir}")
                logger.info(f"Final model saved to {model_path}")
            else:
                logger.info(f"Round {self.current_round} checkpoint saved to {model_path}")
                
        except Exception as e:
            error_msg = f"Error saving model: {str(e)}"
            self.log(error_msg)
            logger.error(error_msg)
        
    def receive_data(self, client_socket):
        """Legacy method - use _receive_with_timeout instead"""
        return self._receive_with_timeout(client_socket)


def main(exp_base=None):
    """Main entry point for the server application.
    
    Args:
        exp_base: Optional path to experiments base directory
    """
    try:
        # Create the root window
        root = tk.Tk()
        root.title("Federated Learning Server")
        
        # Update server config with experiment base if provided
        if exp_base:
            DEFAULT_SERVER_CONFIG['exp_base'] = exp_base
        
        # Create the GUI application
        app = ServerGUI(root)  # Pass the root window to ServerGUI
        
        # Configure window close behavior
        def on_closing():
            if app.server_running:
                if messagebox.askokcancel("Quit", "Server is running. Do you want to stop and quit?"):
                    app.stop_server()
                    root.destroy()
            else:
                root.destroy()
        
        root.protocol("WM_DELETE_WINDOW", on_closing)
        
        # Set minimum window size
        root.minsize(600, 500)
        
        # Start the GUI event loop
        root.mainloop()
        
    except Exception as e:
        logger.error(f"Fatal error in main: {str(e)}")
        raise


if __name__ == "__main__":
    main()