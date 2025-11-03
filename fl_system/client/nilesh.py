import tkinter as tk
from tkinter import ttk, filedialog
import numpy as np
import socket
import json
import threading
import pandas as pd
from sklearn.preprocessing import StandardScaler
from typing import Optional
import sys
import os
import time
import pickle
import zlib
import base64
import random
import hashlib
from tqdm import tqdm

import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

# Set up import paths
fl_system_path = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if fl_system_path not in sys.path:
    sys.path.insert(0, fl_system_path)

# Import project modules
from fl_system.model import FederatedAutoencoder
from fl_system.utils import setup_logging, setup_tensorflow, Timer
from fl_system.protocol import ProtocolHandler, MessageType  # Import from protocol module

# Custom exceptions
class TransferError(Exception):
    """Raised when there is an error during model transfer."""
    pass

class ClientGUI:
    def show_success_dialog(self, message):
        """Show a custom success dialog with animation."""
        dialog = tk.Toplevel(self.root)
        dialog.title("Success!")
        dialog.geometry("300x200")
        dialog.transient(self.root)
        dialog.grab_set()
        
        # Success icon (checkmark)
        success_label = ttk.Label(dialog, text="✅", font=("Arial", 48))
        success_label.pack(pady=10)
        
        # Success message
        msg_label = ttk.Label(dialog, text=message, wraplength=250)
        msg_label.pack(pady=10)
        
        # OK button
        ttk.Button(dialog, text="OK", command=dialog.destroy).pack(pady=10)
        
        # Center the dialog
        dialog.update_idletasks()
        width = dialog.winfo_width()
        height = dialog.winfo_height()
        x = (self.root.winfo_width() // 2) - (width // 2)
        y = (self.root.winfo_height() // 2) - (height // 2)
        dialog.geometry(f"+{x}+{y}")
        
        # Fade-in animation
        dialog.attributes('-alpha', 0.0)
        for i in range(11):
            dialog.attributes('-alpha', i/10)
            dialog.update()
            time.sleep(0.05)
    
    def show_success_indicator(self):
        """Show a temporary success indicator in the main window."""
        indicator = ttk.Label(self.transfer_frame, text="✅ Transfer Complete!", 
                            foreground='green', font=("Arial", 12, "bold"))
        indicator.grid(row=2, column=0, columnspan=2, pady=5)
        self.root.update_idletasks()
        
        # Remove indicator after 5 seconds
        self.root.after(5000, indicator.destroy)
    
    def __init__(self, root):
        # Set up TensorFlow configuration
        setup_tensorflow()
        
        # Set up logging
        self.logger = setup_logging('fl_client', 'client.log')
        
        # Initialize GUI
        self.root = root
        self.root.title("Federated Learning Client Interface")
        self.root.geometry("800x800")  # Set a reasonable starting size
        
        # Configure logging
        self.logger = setup_logging('fl_client', 'client.log')
        
        # Create the main container with padding
        self.main_frame = ttk.Frame(self.root, padding="10")
        self.main_frame.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        # Status Frame
        self.status_frame = ttk.LabelFrame(self.main_frame, text="Connection Status", padding="5")
        self.status_frame.grid(row=0, column=0, columnspan=2, sticky=(tk.W, tk.E), padx=5, pady=5)
        
        self.status_var = tk.StringVar(value="Disconnected")
        self.status_label = ttk.Label(self.status_frame, textvariable=self.status_var)
        self.status_label.grid(row=0, column=0, padx=5, pady=5)
        
        # Progress Frame
        self.progress_frame = ttk.LabelFrame(self.main_frame, text="Transfer Progress", padding="5")
        self.progress_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E), padx=5, pady=5)
        
        # Progress bar with percentage label
        progress_container = ttk.Frame(self.progress_frame)
        progress_container.grid(row=0, column=0, columnspan=2, padx=5, pady=5, sticky=(tk.W, tk.E))
        
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(
            progress_container,
            mode='determinate',
            variable=self.progress_var,
            length=300
        )
        self.progress_bar.grid(row=0, column=0, sticky=(tk.W, tk.E), padx=(0, 5))
        
        # Add percentage label
        self.progress_label = ttk.Label(progress_container, text="0%")
        self.progress_label.grid(row=0, column=1, sticky=tk.W)
        
        # Style the progress bar
        style = ttk.Style()
        style.configure("Custom.Horizontal.TProgressbar", 
                       troughcolor='light gray',
                       background='green',
                       thickness=20)
        
        # Transfer statistics
        self.transfer_frame = ttk.Frame(self.progress_frame)
        self.transfer_frame.grid(row=1, column=0, columnspan=2, sticky=(tk.W, tk.E))
        
        self.transfer_status_var = tk.StringVar(value="Status: Ready")
        self.transfer_size_var = tk.StringVar(value="Size: 0 / 0 MB")
        self.transfer_speed_var = tk.StringVar(value="Speed: 0 MB/s")
        self.transfer_time_var = tk.StringVar(value="Time: 0s")
        
        ttk.Label(self.transfer_frame, textvariable=self.transfer_status_var).grid(row=0, column=0, padx=5)
        ttk.Label(self.transfer_frame, textvariable=self.transfer_size_var).grid(row=0, column=1, padx=5)
        ttk.Label(self.transfer_frame, textvariable=self.transfer_speed_var).grid(row=0, column=2, padx=5)
        ttk.Label(self.transfer_frame, textvariable=self.transfer_time_var).grid(row=0, column=3, padx=5)
        
        # Log Frame
        self.log_frame = ttk.LabelFrame(self.main_frame, text="Activity Log", padding="5")
        self.log_frame.grid(row=2, column=0, columnspan=2, sticky=(tk.W, tk.E, tk.N, tk.S), padx=5, pady=5)
        
        self.log_text = tk.Text(self.log_frame, height=10, width=70)
        self.log_text.grid(row=0, column=0, sticky=(tk.W, tk.E, tk.N, tk.S))
        
        log_scrollbar = ttk.Scrollbar(self.log_frame, orient="vertical", command=self.log_text.yview)
        log_scrollbar.grid(row=0, column=1, sticky=(tk.N, tk.S))
        self.log_text['yscrollcommand'] = log_scrollbar.set
        
        # Configure text tags for colored output
        self.log_text.tag_configure("success", foreground="green")
        self.log_text.tag_configure("error", foreground="red")
        self.log_text.tag_configure("warning", foreground="orange")
        self.log_text.tag_configure("info", foreground="blue")
        
        # Default client configuration
        self.CLIENT_CONFIG = {
            'host': 'localhost',
            'exp_dir': os.path.join(fl_system_path, 'experiments', f'client_{random.randint(1000000000, 9999999999)}'),
            'port': 5000,
            'socket_timeout': 30,
            'heartbeat_interval': 5.0,  # Match server's interval
            'heartbeat_timeout': 30.0,  # Match server's timeout
            'reconnect_timeout': 30,
            'max_reconnect_attempts': 5,
            'backoff_factor': 2.0,
            'handshake_timeout': 10,
            'buffer_size': 8 * 1024 * 1024  # 8MB buffer size
        }
        
        # Connection state
        self.connected = False
        self.socket = None
        self.socket_lock = threading.Lock()  # Thread synchronization lock
        self.client_id = None
        self.session_id = None
        
        # Initialize protocol handler
        # Protocol handler for client must run in client mode and use explicit keyword
        # arguments to avoid accidental positional-argument misordering.
        self.protocol = ProtocolHandler(
            model=None,  # Will be set after model initialization
            mode="client",
            logger=self.logger,
            exp_dir=os.path.join(fl_system_path, 'experiments')
        )
        
        # Connection state
        self.heartbeat_active = False
        self.connection_timeout = self.CLIENT_CONFIG['socket_timeout']
        
        # Configure TCP keepalive
        self.keepalive_time = 10  # Keepalive time in seconds
        self.keepalive_interval = 3  # Keepalive interval in seconds
        self.keepalive_retries = 3  # Number of keepalive retries
        self.heartbeat_thread = None
        self.last_heartbeat = 0
        self.reconnect_delay = 1.0  # Initial reconnect delay in seconds
        self.max_reconnect_delay = 30.0  # Maximum reconnect delay
        
        # Initialize data and model state
        self.train_data = None
        self.scaler = StandardScaler()
        self.model = None
        
        # Initialize heartbeat control flags
        self._suppress_heartbeat = False
        self._heartbeat_active = False
        
        # Initialize thread control
        self.heartbeat_thread = None
        
        self._initialize_model()
        
        # Setup GUI elements
        self.setup_gui()

    def toggle_connection(self):
        """Toggle the connection state between connected and disconnected."""
        if not self.connected:
            self.connect_to_server()
        else:
            self.disconnect_from_server()
            
    def send_model_update(self):
        """Send local model weights to server with improved reliability."""
        try:
            if not self.is_connected():
                return False
                
            # Get model weights and biases
            weights = self.model.get_weights()
            
            # Add model metadata
            weights_info = {
                'weights': weights,
                'timestamp': time.time(),
                'client_id': self.client_id,
                'round': self.current_round
            }
            
            # Suppress heartbeat during model transfer
            self._suppress_heartbeat = True
            
            try:
                # Serialize weights with metadata
                serialized = pickle.dumps(weights_info)
                
                # Optimize chunk size based on payload size
                total_size = len(serialized)
                chunk_size = min(2 * 1024 * 1024, max(64 * 1024, total_size // 10))  # Dynamic chunk size
                total_chunks = (total_size + chunk_size - 1) // chunk_size
                
                # Calculate overall checksum
                overall_checksum = hashlib.sha256(serialized).hexdigest()
                
                # Update transfer status in GUI
                self.transfer_status_var.set("Preparing Model Update")
                self.transfer_size_var.set(f"Size: {len(serialized) / (1024*1024):.2f} MB")
                self.transfer_progress_var.set(0)
                self.root.update_idletasks()
                
                # Configure socket for large transfer
                with self.socket_lock:
                    self._configure_socket_for_transfer(self.socket)
                
                # Send initial message with metadata
                init_msg = {
                    'type': MessageType.MODEL_UPDATE.value,
                    'payload': {
                        'client_id': self.client_id,
                        'round': self.current_round,
                        'total_chunks': total_chunks,
                        'total_size': len(serialized),
                        'metrics': {
                            'loss': float(self._local_losses[-1]) if self._local_losses else None,
                            'local_epochs': self.local_epochs,
                            'samples_trained': len(self.train_data) if hasattr(self, 'train_data') else 0
                        }
                    }
                }
                
                # Send init message and wait for server ack atomically to avoid heartbeat interference
                init_attempts = 3
                init_ack = None
                for attempt in range(init_attempts):
                    with self.socket_lock:
                        if not self.protocol.send_message(self.socket, init_msg):
                            # send failed, try again
                            pass
                        else:
                            # Wait for immediate ack from server, buffering other messages
                            init_ack = None
                            start_wait = time.time()
                            while time.time() - start_wait < 10:
                                success, msg = self.protocol.receive_message(self.socket, timeout=5)
                                if not success or not msg:
                                    continue
                                mtype = msg.get('type')
                                if mtype in (MessageType.MODEL_UPDATE_ACK.value, 'model_update_ack'):
                                    init_ack = msg
                                    break
                                # Buffer unexpected messages for later processing
                                with self._buffer_lock:
                                    self._buffered_messages.append(msg)
                            if init_ack:
                                break
                    if attempt == init_attempts - 1:
                        raise Exception("Failed to send/receive model update init acknowledgment")
                    time.sleep(1)
                
                # Initialize transfer tracking
                start_time = time.time()
                bytes_sent = 0
                self.transfer_status_var.set("Sending Model Update")
                
                # Send chunks with progress tracking. For each chunk send we hold the socket lock
                # around the send+receive pair so heartbeat thread cannot interleave.
                for i in range(total_chunks):
                    start = i * chunk_size
                    end = min(start + chunk_size, len(serialized))
                    chunk = serialized[start:end]
                    
                    # Calculate checksum for chunk validation
                    chunk_hash = hashlib.sha256(chunk).hexdigest()
                    
                    chunk_msg = {
                        'type': 'model_chunk',
                        'payload': {
                            'chunk': chunk,
                            'index': i,
                            'total': total_chunks,
                            'checksum': chunk_hash
                        }
                    }
                    
                    # Enhanced retry logic with exponential backoff
                    retries = 5  # Increased retries
                    ack = None
                    for attempt in range(retries):
                        try:
                            with self.socket_lock:
                                # Send chunk with timeout
                                sent = self.protocol.send_message(self.socket, chunk_msg)
                                if sent:
                                    # Wait for acknowledgment with timeout
                                    success, ack = self.protocol.receive_message(self.socket, timeout=30)
                                    if success and ack and ack.get('type') in (MessageType.MODEL_CHUNK_ACK.value, 'chunk_ack'):
                                        # Verify server received correct chunk
                                        if ack.get('payload', {}).get('chunk_index') == chunk_index:
                                            break
                            
                            if attempt < retries - 1:
                                # Exponential backoff with jitter
                                backoff = min(30, 2 ** attempt + random.uniform(0, 1))
                                time.sleep(backoff)
                                self.log(f"Retrying chunk {i+1}/{total_chunks} (attempt {attempt + 2}/{retries})")
                            else:
                                raise Exception(f"Failed to send/confirm chunk {i+1}/{total_chunks} after {retries} attempts")
                                
                        except Exception as e:
                            if attempt == retries - 1:
                                raise Exception(f"Error sending chunk {i+1}/{total_chunks}: {str(e)}")
                            continue
                    
                    # Update progress
                    bytes_sent += len(chunk)
                    progress = (i + 1) / total_chunks * 100
                    transfer_rate = bytes_sent / (time.time() - start_time) / (1024*1024)  # MB/s
                    
                    self.transfer_progress_var.set(progress)
                    self.transfer_rate_var.set(f"Rate: {transfer_rate:.2f} MB/s")
                    self.transfer_time_var.set(f"Time: {time.time() - start_time:.1f}s")
                    self.log(f"Sent chunk {i+1}/{total_chunks} ({progress:.1f}%)")
                    
                    # Animate transfer in GUI
                    self._animate_transfer_progress(progress)
                    self.root.update_idletasks()
                
                # Wait for final model update acknowledgment atomically (no heartbeat interleaving)
                with self.socket_lock:
                    success, response = self.protocol.receive_message(self.socket)
                if not success or response.get('type') not in (MessageType.MODEL_UPDATE_ACK.value, 'model_update_ack'):
                    raise Exception("Failed to receive model update acknowledgment")
                
                # Wait for processing confirmation
                success, processed = self.protocol.receive_message(self.socket)
                if success and processed.get('type') == 'model_update_processed':
                    self.transfer_status_var.set("Model Update Complete")
                else:
                    self.transfer_status_var.set("Update Sent (Processing)")
                
                return True
                    
            finally:
                self._suppress_heartbeat = False
                self.transfer_progress_var.set(0)
                self.root.update_idletasks()
                
        except Exception as e:
            self.log(f"Error sending model update: {str(e)}")
            return False
            
    def send_heartbeat(self):
        """Send a heartbeat message to the server."""
        try:
            # Check if heartbeat should be suppressed
            if getattr(self, '_suppress_heartbeat', False):
                return True
                
            # Check connection status
            if not hasattr(self, 'socket') or not self.socket or not self.connected:
                return False
                
            # Check if heartbeat is active
            if not getattr(self, '_heartbeat_active', False):
                return False
                
            # Create heartbeat message
            heartbeat_msg = {
                'type': MessageType.HEARTBEAT.value,
                'payload': {
                    'client_id': self.client_id,
                    'timestamp': time.time(),
                    'status': 'active'
                }
            }
            
            # Send message with thread safety
            with self.socket_lock:
                return self.protocol.send_message(self.socket, heartbeat_msg)
            
        except Exception as e:
            self.log(f"Error sending heartbeat: {str(e)}")
            return False
            
    def is_connected(self):
        """Check if client is connected with enhanced verification."""
        if not (self.connected and hasattr(self, 'socket') and self.socket):
            return False
        
        try:
            # Send quick connection test
            test_msg = {'type': 'connection_test', 'timestamp': time.time()}
            if not self.protocol.send_message(self.socket, test_msg):
                self.log("Connection test failed - unable to send")
                return False
                
            # Wait for response
            success, _ = self.protocol.receive_message(self.socket, timeout=5)
            if not success:
                self.log("Connection test failed - no response")
                return False
            
            return True
            
        except Exception as e:
            self.log(f"Connection test failed: {str(e)}")
            self.connected = False
            return False
            
    def update_from_global_model(self, weights):
        """Update local model with global weights."""
        try:
            if not hasattr(self, 'model') or self.model is None:
                raise Exception("Local model not initialized")
                
            # Validate weights structure
            if not isinstance(weights, list):
                raise ValueError("Weights must be a list of numpy arrays")
                
            # Set weights and verify
            try:
                self.model.set_weights(weights)
                self.log("Updated model with global weights")
                return True
            except ValueError as e:
                raise ValueError(f"Weight structure mismatch: {str(e)}")
                
        except Exception as e:
            self.log(f"Error updating model: {str(e)}")
            return False
            
    def register_with_server(self):
        """Register client with the server and obtain a client ID."""
        try:
            # Prepare registration message
            registration = {
                'type': MessageType.REGISTER.value,
                'payload': {
                    'client_type': 'training',
                    'capabilities': {
                        'training': True,
                        'data_loading': True,
                        'encryption': True,
                        'compression': True,
                        'chunked_transfer': True,
                        'heartbeat': True
                    },
                    'version': '1.0',
                    'session_id': getattr(self, 'session_id', None),
                    'metadata': {
                        'model_type': 'autoencoder',
                        'python_version': sys.version,
                        'platform': sys.platform,
                        'client_version': '1.0'
                    }
                }
            }
            
            # Add model and data info if available
            if hasattr(self, 'train_data') and self.train_data is not None:
                registration['payload']['data_info'] = {
                    'samples': len(self.train_data),
                    'features': self.train_data.shape[1] if len(self.train_data.shape) > 1 else None,
                    'data_type': str(self.train_data.dtype)
                }
                
            # Set appropriate timeout for registration
            self.socket.settimeout(30)  # 30 seconds for registration
            
            try:
                # Send registration request
                if not self.protocol.send_message(self.socket, registration):
                    raise ConnectionError("Failed to send registration request")
                
                # Wait for response
                success, response = self.protocol.receive_message(self.socket)
                if not success or not response:
                    raise ConnectionError("Failed to receive registration response")
                    
                # Verify response type
                if response.get('type') != MessageType.REGISTER_RESPONSE.value:
                    raise ValueError(f"Invalid response type: {response.get('type')}")

                # Extract payload (log for debugging why validation may fail)
                resp_payload = response.get('payload', {}) if isinstance(response, dict) else {}
                try:
                    self.logger.debug(f"Registration response payload: {resp_payload}")
                except Exception:
                    pass

                # If payload is not a dict (legacy), coerce to dict with error field
                if not isinstance(resp_payload, dict):
                    resp_payload = {'error': str(resp_payload)}

                # Check status inside payload
                if resp_payload.get('status') != 'success':
                    raise ValueError(f"Registration failed: {resp_payload.get('error', 'Unknown error')}")

                # Process configuration
                config = resp_payload.get('config', {})
                if not config:
                    raise ValueError("No configuration in registration response")
                
                # Update client configuration
                self.client_id = config.get('client_id')
                if not self.client_id:
                    raise ValueError("No client ID provided")
                    
                # Update training parameters
                self.max_rounds = config.get('max_rounds', getattr(self, 'max_rounds', 50))
                self.local_epochs = config.get('local_epochs', getattr(self, 'local_epochs', 1))
                self.batch_size = config.get('batch_size', getattr(self, 'batch_size', 32))
                self.current_round = config.get('current_round', 0)
                
                # Update model config if provided
                if model_config := config.get('model_config'):
                    if hasattr(self.model, 'update_config'):
                        self.model.update_config(model_config)
                        
                # Update training config
                if training_config := config.get('training_config'):
                    self.learning_rate = training_config.get('learning_rate', 0.001)
                    self.validation_split = training_config.get('validation_split', 0.1)
                
                # Mark as connected
                self.connected = True
                self._temp_connected = True
                
                # Update UI
                if hasattr(self, 'connect_button'):
                    self.connect_button.configure(text="Disconnect")
                if hasattr(self, 'status_var'):
                    self.status_var.set("Status: Connected")
                
                # Reset socket timeout to default for normal operation
                self.socket.settimeout(None)
                
                self.log(f"Successfully registered with server as client {self.client_id}")
                return True
                
            except (socket.timeout, ConnectionError) as e:
                self.log(f"Connection error during registration: {str(e)}")
                self.logger.error(f"Registration connection error: {str(e)}")
                return False
                
            except ValueError as e:
                self.log(f"Invalid registration data: {str(e)}")
                self.logger.error(f"Registration validation error: {str(e)}")
                return False
                
            except Exception as e:
                self.log(f"Unexpected error during registration: {str(e)}")
                self.logger.error(f"Registration error: {str(e)}")
                return False
                
        except Exception as e:
            self.logger.error(f"Fatal registration error: {str(e)}")
            return False
            
        except TimeoutError:
            raise  # Re-raise timeout errors
        except Exception as e:
            self.log(f"Registration failed: {str(e)}")
            self.logger.error(f"Registration failed: {str(e)}", exc_info=True)
            return False
        # Initialize GUI
        self.root = root
        self.root.title("FL Client Interface")
        self.timer = Timer()  # For tracking operations
        
        # Client state
        self.connected = False
        self.model = None
        self.train_data = None
        self.socket = None
        self.protocol = None
        self.heartbeat_thread = None
        self.session_id = None
        # Server connection details
        self.server_host = 'localhost'
        self.server_port = 5000

        # Lock to synchronize socket access between threads (heartbeats / training)
        import threading as _threading
        self.socket_lock = _threading.Lock()
        # Flag to suppress heartbeat during critical exchanges
        self._suppress_heartbeat = False
        # Message sequence counter for message ordering
        self.message_sequence = 0

        # Training state
        self.current_round = 0
        self.max_rounds = 50  # Default value, will be updated from server
        self.local_epochs = 1  # Changed to 1 epoch
        self.batch_size = 32
        self.training_active = False
        self.client_id = None
        # Local loss history for plotting
        self._local_losses = []

        self.setup_gui()
        
    def _configure_socket_for_transfer(self, sock):
        """Configure socket settings for large data transfers."""
        try:
            # Increase socket buffers for better throughput
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8388608)  # 8MB send buffer
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 8388608)  # 8MB receive buffer
            
            # Disable Nagle's algorithm for faster small packets
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            
            # Enable keepalive
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            
            # Windows-specific keepalive settings
            if hasattr(socket, 'SIO_KEEPALIVE_VALS'):
                sock.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 10000, 3000))
            
            # Set timeouts
            sock.settimeout(30.0)  # 30 second timeout
            
        except Exception as e:
            self.logger.warning(f"Could not fully configure socket: {str(e)}")
            
    def _configure_socket_for_connection(self, sock):
        """Configure initial socket settings for connection."""
        try:
            # Basic socket settings
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            
            # Reasonable buffer sizes for connection
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 262144)  # 256KB
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 262144)  # 256KB
            
            # Windows-specific keepalive settings
            if hasattr(socket, 'SIO_KEEPALIVE_VALS'):
                sock.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 10000, 3000))
                
            # Set initial timeout
            sock.settimeout(30.0)  # 30 second timeout for connection
            
        except Exception as e:
            self.logger.warning(f"Could not fully configure socket: {str(e)}")

    def _animate_transfer_progress(self, progress):
        """Animate the transfer progress in the GUI."""
        try:
            # Calculate particle position based on progress
            start_x = 115
            end_x = 125
            distance = end_x - start_x
            current_x = start_x + (distance * (progress / 100))
            
            # Move the transfer particle
            self.transfer_canvas.coords('transfer_particle', 
                                      current_x - 5, 45,  # top-left
                                      current_x + 5, 55)  # bottom-right
            
            # Show particle during transfer
            self.transfer_canvas.itemconfigure('transfer_particle', state='normal')
            
            # Hide particle if complete
            if progress >= 100:
                self.transfer_canvas.itemconfigure('transfer_particle', state='hidden')
                
        except Exception as e:
            self.log(f"Animation error: {str(e)}")

    def _buffer_pop_by_type(self, expected_types):
        """Pop and return first buffered message matching expected_types (list of strings)."""
        with self._buffer_lock:
            for i, msg in enumerate(self._buffered_messages):
                if msg and msg.get('type') in expected_types:
                    return self._buffered_messages.pop(i)
        return None
            
    def train_local_model(self):
        """Train the local model on local data."""
        if not hasattr(self, 'model') or not hasattr(self, 'train_data'):
            self.log("Error: Model or training data not initialized")
            return False
            
        try:
            self.training_active = True
            self.log(f"Starting local training...")
            self.log(f"Training initialized: Round {self.current_round}/{self.max_rounds}")
            self.log(f"Local epochs per round: {self.local_epochs}")
            self.log(f"Batch size: {self.batch_size}")
            
            # Clear previous loss history
            self._local_losses = []
            
            # Train for specified number of epochs
            for epoch in range(self.local_epochs):
                epoch_losses = []
                total_batches = len(self.train_data) // self.batch_size
                
                for batch in range(total_batches):
                    start_idx = batch * self.batch_size
                    end_idx = start_idx + self.batch_size
                    
                    # Get batch data
                    batch_data = self.train_data[start_idx:end_idx]
                    
                    # Train on batch
                    history = self.model.model.fit(
                        batch_data, batch_data,
                        batch_size=len(batch_data),
                        epochs=1,
                        verbose=0
                    )
                    loss = history.history['loss'][0]
                    epoch_losses.append(loss)
                    
                    # Log progress
                    if batch == 0:
                        self.log(f"Epoch {epoch+1}, Batch {batch+1}/{total_batches}, Loss: {loss:.4f}")
                    
                # Store average epoch loss
                avg_loss = sum(epoch_losses) / len(epoch_losses)
                self._local_losses.append(avg_loss)
                self.log(f"Epoch {epoch+1} complete, Average Loss: {avg_loss:.4f}")
                
            # Send model update to server
            if not self.send_model_update():
                raise Exception("Failed to send model update to server")
                
            return True
            
        except Exception as e:
            self.log(f"Training error: {str(e)}")
            return False
            
        finally:
            self.training_active = False
    
    def _initialize_model(self):
        """Initialize the federated learning model."""
        try:
            # Create model with default input dimension
            self.model = FederatedAutoencoder(input_dim=123, channels=1)
            self.logger.info("Model initialized successfully")
        except Exception as e:
            self.logger.error(f"Error initializing model: {str(e)}")
            self.model = None
            
    def send_message(self, message, timeout=None, retries=3):
        """Send a message to the server with enhanced reliability and error handling.
        
        Args:
            message: The message to send (dict with type and payload, or message type string)
            timeout: Optional timeout in seconds
            retries: Number of retry attempts for transient failures
            
        Returns:
            bool: True if message was sent successfully, False otherwise
        """
        attempt = 0
        delay = 1.0
        last_error = None
        
        while attempt < retries:
            try:
                if not self.connected or not self.socket:
                    if attempt == 0:
                        self.logger.warning("Not connected, attempting to reconnect...")
                    
                    # Try to reconnect with exponential backoff
                    reconnect_timeout = min(5 * (2 ** attempt), 30)  # Cap at 30 seconds
                    if not self.reconnect(timeout=reconnect_timeout):
                        attempt += 1
                        if attempt < retries:
                            backoff_time = min(delay * (2 ** attempt), 10)
                            self.logger.info(f"Waiting {backoff_time}s before retry {attempt + 1}")
                            time.sleep(backoff_time)
                        continue
                    
                    # Verify connection after reconnect
                    if not self._verify_connection():
                        raise ConnectionError("Connection verification failed after reconnect")
                    
                # Set socket timeout if specified
                if timeout:
                    self.socket.settimeout(timeout)
                    
                with self.socket_lock:
                    try:
                        # Verify socket is still valid
                        self.socket.getpeername()
                        
                        # Configure socket for sending
                        self._configure_socket_for_transfer(self.socket)
                        
                        # Set specific timeout for this operation
                        if timeout:
                            self.socket.settimeout(timeout)
                            
                        # Use protocol handler to send the message
                        success = self.protocol.send_message(self.socket, message)
                        
                        if not success:
                            raise ConnectionError("Protocol handler failed to send message")
                            
                        # Verify the connection is still good after sending
                        self.socket.getpeername()
                        
                        return True
                        
                    except (socket.error, ConnectionError) as e:
                        self.logger.error(f"Send error: {str(e)}")
                        raise
                        
                    finally:
                        # Reset socket timeout to default
                        if timeout:
                            self.socket.settimeout(30.0)  # Reset to default timeout
                            
            except (socket.error, ConnectionError) as e:
                last_error = str(e)
                self.logger.warning(f"Send attempt {attempt + 1} failed: {last_error}")
                self.connected = False
                
                # Try to reconnect before next attempt
                attempt += 1
                if attempt < retries:
                    time.sleep(delay)
                    delay = min(delay * 2, 10)  # Exponential backoff capped at 10s
                    
            except Exception as e:
                self.logger.error(f"Unexpected error sending message: {str(e)}")
                return False
                
        self.logger.error(f"Failed to send message after {retries} attempts. Last error: {last_error}")
        return False
            
    def load_data(self, file_path=None):
        """Load and preprocess training data."""
        try:
            if file_path is None:
                file_path = 'modelling/cleaned_dataset.csv'
            
            # Load data
            data = pd.read_csv(file_path)
            X = data.iloc[:, :-1].values  # All columns except last
            
            # Scale data
            X_scaled = self.scaler.fit_transform(X)
            
            # Reshape for autoencoder (samples, timesteps, features)
            self.train_data = X_scaled.reshape(-1, X_scaled.shape[1], 1)
            
            # Log data info
            self.logger.info(f"Data loaded: {self.train_data.shape} samples")
            self.log(f"Data loaded: {self.train_data.shape} samples")
            
            # Initialize/update model if needed
            if hasattr(self, 'model') and self.model is not None:
                input_dim = self.train_data.shape[1]
                current_input_dim = getattr(self.model, 'input_dim', None)
                if input_dim != current_input_dim:
                    self.logger.info(f"Reinitializing model with input_dim={input_dim}")
                    self.log(f"Initializing model with input_dim={input_dim}")
                    self.model = FederatedAutoencoder(input_dim=input_dim, channels=1)
                    
            # Initialize model if not already done
            if not hasattr(self, 'model') or self.model is None:
                input_dim = self.train_data.shape[1]
                self.logger.info(f"Initializing model with input_dim={input_dim}")
                self.log(f"Initializing model with input_dim={input_dim}")
                self.model = FederatedAutoencoder(input_dim=input_dim, channels=1)
            
            return True
            
        except Exception as e:
            self.logger.error(f"Error loading data: {str(e)}")
            self.log(f"Error loading data: {str(e)}")
            return False
            
    def setup_gui(self):
        # Apply a clean theme and basic styles
        style = ttk.Style(self.root)
        try:
            style.theme_use('clam')
        except Exception:
            pass

        title_font = ('Segoe UI', 11, 'bold')
        label_font = ('Segoe UI', 10)

        # Main layout
        self.root.geometry('950x600')
        self.root.minsize(800, 500)
        main = ttk.Frame(self.root, padding=12)
        main.grid(row=0, column=0, sticky='nsew')
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # Left column: controls and log
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 12))
        main.columnconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        # Top control row
        ctrl = ttk.Frame(left)
        ctrl.grid(row=0, column=0, sticky='ew')
        ctrl.columnconfigure(0, weight=1)
        self.status_var = tk.StringVar(value='Status: Disconnected')
        ttk.Label(ctrl, textvariable=self.status_var, font=label_font).grid(row=0, column=0, sticky='w')
        self.connect_button = ttk.Button(ctrl, text='Connect', command=self.toggle_connection)
        self.connect_button.grid(row=0, column=1, sticky='e', padx=6)

        # Secondary control row
        ctrl2 = ttk.Frame(left)
        ctrl2.grid(row=1, column=0, sticky='ew', pady=(8, 4))
        ttk.Button(ctrl2, text='Load Data', command=self.load_data_dialog).grid(row=0, column=0, sticky='w')
        self.arch_button = ttk.Button(ctrl2, text='Show Architecture', command=self.show_architecture)
        self.arch_button.grid(row=0, column=1, sticky='w', padx=8)

        # Progress bar
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(left, variable=self.progress_var, maximum=100)
        self.progress_bar.grid(row=2, column=0, sticky='ew', pady=(6, 12))

        # Training status
        self.train_status_var = tk.StringVar(value='Training Status: Not Started')
        ttk.Label(left, textvariable=self.train_status_var, font=label_font).grid(row=3, column=0, sticky='w')

        # Log area with scrollbars
        log_frame = ttk.LabelFrame(left, text='Client Log')
        log_frame.grid(row=4, column=0, sticky='nsew', pady=8)
        left.rowconfigure(4, weight=1)
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)
        self.log_text = tk.Text(log_frame, height=12, wrap='none', font=('Consolas', 10))
        vbar = ttk.Scrollbar(log_frame, orient='vertical', command=self.log_text.yview)
        hbar = ttk.Scrollbar(log_frame, orient='horizontal', command=self.log_text.xview)
        self.log_text.configure(yscrollcommand=vbar.set, xscrollcommand=hbar.set)
        self.log_text.grid(row=0, column=0, sticky='nsew')
        vbar.grid(row=0, column=1, sticky='ns')
        hbar.grid(row=1, column=0, sticky='ew')

        # Bottom buttons
        bottom = ttk.Frame(left)
        bottom.grid(row=5, column=0, sticky='ew', pady=(8,0))
        ttk.Button(bottom, text='Exit', command=self.root.quit).grid(row=0, column=0, sticky='w')

        # Right column: training visualizations
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky='n', padx=(12,0))
        main.columnconfigure(1, weight=0)

        info_frame = ttk.LabelFrame(right, text='Local Training', padding=8)
        info_frame.grid(row=0, column=0, sticky='n')
        self.local_epoch_var = tk.StringVar(value='Epoch: -')
        ttk.Label(info_frame, textvariable=self.local_epoch_var, font=label_font).grid(row=0, column=0, sticky='w')
        self.local_loss_var = tk.StringVar(value='Loss: -')
        ttk.Label(info_frame, textvariable=self.local_loss_var, font=label_font).grid(row=1, column=0, sticky='w')

        # Loss plot (bigger)
        self.fig, self.ax = plt.subplots(figsize=(5,3))
        self.ax.set_title('Local Loss')
        self.ax.set_xlabel('Epoch')
        self.ax.set_ylabel('Loss')
        self.loss_line, = self.ax.plot([], [], '-o')
        self.loss_canvas = FigureCanvasTkAgg(self.fig, master=info_frame)
        self.loss_canvas.get_tk_widget().grid(row=2, column=0, pady=6)

        # Transfer visualization
        trans_frame = ttk.LabelFrame(right, text='Transfer Status', padding=6)
        trans_frame.grid(row=1, column=0, sticky='n', pady=6)
        
        # Transfer progress indicators
        self.transfer_status_var = tk.StringVar(value='No Transfer Active')
        ttk.Label(trans_frame, textvariable=self.transfer_status_var, font=label_font).grid(row=0, column=0, columnspan=2, sticky='w', padx=5, pady=2)
        
        self.transfer_size_var = tk.StringVar(value='Size: -')
        ttk.Label(trans_frame, textvariable=self.transfer_size_var, font=label_font).grid(row=1, column=0, sticky='w', padx=5, pady=2)
        
        self.transfer_rate_var = tk.StringVar(value='Rate: -')
        ttk.Label(trans_frame, textvariable=self.transfer_rate_var, font=label_font).grid(row=1, column=1, sticky='w', padx=5, pady=2)
        
        self.transfer_time_var = tk.StringVar(value='Time: -')
        ttk.Label(trans_frame, textvariable=self.transfer_time_var, font=label_font).grid(row=2, column=0, columnspan=2, sticky='w', padx=5, pady=2)
        
        # Transfer progress bar
        self.transfer_progress_var = tk.DoubleVar(value=0.0)
        self.transfer_progress_bar = ttk.Progressbar(trans_frame, variable=self.transfer_progress_var, maximum=100)
        self.transfer_progress_bar.grid(row=3, column=0, columnspan=2, sticky='ew', padx=5, pady=5)
        
        # Transfer animation canvas
        self.transfer_canvas = tk.Canvas(trans_frame, width=240, height=100, bg='white', bd=1, relief='solid')
        self.transfer_canvas.grid(row=4, column=0, columnspan=2, pady=5)
        self.transfer_canvas.create_rectangle(10,30,110,70, fill='#d0f0c0', tags='local_box')
        self.transfer_canvas.create_text(60,50, text='Local', tags='local_text')
        self.transfer_canvas.create_rectangle(130,30,230,70, fill='#f0d0d0', tags='global_box')
        self.transfer_canvas.create_text(180,50, text='Global', tags='global_text')
        
        # Transfer animation elements
        self.transfer_canvas.create_line(110,50,130,50, fill='#808080', width=2, tags='transfer_line')
        self.transfer_canvas.create_oval(115,45,125,55, fill='#4CAF50', tags='transfer_particle', state='hidden')

        # Final layout adjustments and initializations
        try:
            # Initialize default training parameters from config
            from fl_system.config import TRAINING_CONFIG, MODEL_CONFIG
            self.max_rounds = TRAINING_CONFIG.get('max_rounds', 50)
            self.local_epochs = MODEL_CONFIG.get('epochs', 5)
            self.batch_size = MODEL_CONFIG.get('batch_size', 32)
            self.current_round = 0
            self.message_sequence = 0
            
            # Initialize the model
            import tensorflow as tf
            self.model = tf.keras.Sequential([
                tf.keras.layers.Dense(64, activation='relu', input_dim=123),
                tf.keras.layers.Dense(32, activation='relu'),
                tf.keras.layers.Dense(2, activation='sigmoid')
            ])
            self.model.compile(optimizer='adam', loss='binary_crossentropy', metrics=['accuracy'])
            
            # Initialize transfer status
            self.transfer_status_var.set("No Transfer Active")
            
            # Update GUI
            self.root.update_idletasks()
            
        except Exception as e:
            print(f"Error initializing GUI parameters: {str(e)}")
            self.log(f"Initialization error: {str(e)}")
            # Set defaults if config import fails
            self.max_rounds = 50
            self.local_epochs = 5
            self.batch_size = 32
            self.current_round = 0
            self.message_sequence = 0
            self.transfer_status_var.set("No Transfer Active")

    def receive_message(self, timeout=30):
        """Receive a message from the server with enhanced reliability and error handling."""
        if not self.socket:
            self.log("No socket connection")
            return None
            
        lock_acquired = False
        try:
            # Thread-safe receive with proper lock handling
            if not self.socket_lock.acquire(timeout=timeout):
                self.logger.error("Failed to acquire socket lock for receive")
                return None
                
            lock_acquired = True
            
            # Set socket timeout
            self.socket.settimeout(timeout)
            self.log("Waiting for server response...")
            
            # Receive message length (4 bytes)
            length_bytes = self._receive_exactly(4)
            if not length_bytes:
                self.logger.error("Failed to receive message length")
                return None
                
            # Parse message length
            try:
                message_length = int.from_bytes(length_bytes, byteorder='big')
                if message_length <= 0 or message_length > 100 * 1024 * 1024:  # Max 100MB message
                    raise ValueError(f"Invalid message length: {message_length}")
            except ValueError as e:
                self.logger.error(f"Invalid message length received: {e}")
                return None
                
            self.log(f"Receiving message of length: {message_length} bytes")
            
            # Receive the message data
            message_bytes = b''
            while len(message_bytes) < message_length:
                remaining = message_length - len(message_bytes)
                chunk = self.socket.recv(min(8192, remaining))
                if not chunk:
                    self.log("Connection closed by server while receiving message")
                    self.connected = False
                    return None
                message_bytes += chunk
                
            # Parse the message
            try:
                message = json.loads(message_bytes.decode('utf-8'))
                self.log(f"Received message type: {message.get('type')}")
                return message
            except json.JSONDecodeError as e:
                self.log(f"Failed to decode JSON message: {e}")
                return None

        except socket.timeout:
            self.log("Socket timeout while receiving message")
            return None
            
        except socket.error as e:
            self.log(f"Socket error in receive_message: {str(e)}")
            self.connected = False
            # Attempt reconnection on socket errors
            try:
                if self.reconnect():
                    return None  # Let caller retry the operation
            except Exception as reconnect_err:
                self.log(f"Failed to reconnect: {str(reconnect_err)}")
            return None
            
        except Exception as e:
            self.log(f"Error in receive_message: {e}")
            return None
            
        finally:
            # Release lock if we acquired it
            if lock_acquired:
                try:
                    self.socket_lock.release()
                except Exception:
                    pass

    def send_and_receive_atomic(self, message: dict, timeout: float = 30) -> Optional[dict]:
        """Send a message and wait for its response while holding the socket lock.

        This prevents concurrent threads (heartbeats) from interleaving their sends/receives
        between the application's request and its expected response.
        """
        try:
            self.socket_lock.acquire()
            # prepare serialized message
            msg = {
                'type': message.get('type', 'message'),
                'timestamp': message.get('timestamp', time.time()),
                'payload': message.get('payload', {})
            }
            serialized = json.dumps(msg, default=str).encode('utf-8')

            # send length + payload
            length = len(serialized)
            length_bytes = length.to_bytes(4, byteorder='big')
            self.socket.settimeout(timeout)
            self.socket.sendall(length_bytes + serialized)

            # receive length
            length_bytes = b''
            while len(length_bytes) < 4:
                chunk = self.socket.recv(4 - len(length_bytes))
                if not chunk:
                    return None
                length_bytes += chunk

            message_length = int.from_bytes(length_bytes, byteorder='big')

            # receive payload
            message_bytes = b''
            while len(message_bytes) < message_length:
                remaining = message_length - len(message_bytes)
                chunk = self.socket.recv(min(8192, remaining))
                if not chunk:
                    return None
                message_bytes += chunk

            try:
                return json.loads(message_bytes.decode('utf-8'))
            except Exception:
                return None
        except Exception as e:
            self.log(f"Error in atomic send/receive: {e}")
            return None
        finally:
            try:
                self.socket_lock.release()
            except Exception:
                pass

    def _send_message_with_retry(self, message, retries=3, delay=1.0, timeout=30):
        """Send a message with simple retry logic and terminal logs."""
        for attempt in range(1, retries + 1):
            self.log(f"Attempt {attempt} to send message: {message.get('type')}")
            print(f"[SEND-RETRY] attempt={attempt} type={message.get('type')}")
            ok = self.send_message(message, timeout=timeout)
            if ok:
                return True
            time.sleep(delay)
            delay *= 2
        self.log(f"All retries failed for message type: {message.get('type')}")
        print(f"[SEND-RETRY-FAIL] type={message.get('type')}")
        return False

    def _receive_exactly(self, n_bytes, timeout=None):
        """Receive exactly n_bytes with robust error handling."""
        if timeout:
            self.socket.settimeout(timeout)
            
        data = b''
        start_time = time.time()
        try:
            while len(data) < n_bytes:
                if timeout:
                    remaining_time = timeout - (time.time() - start_time)
                    if remaining_time <= 0:
                        raise socket.timeout()
                    self.socket.settimeout(remaining_time)
                
                chunk = self.socket.recv(min(8192, n_bytes - len(data)))
                if not chunk:
                    self.logger.error("Connection closed by peer during receive")
                    return None
                data += chunk
            return data
        except socket.timeout:
            self.logger.error(f"Timeout receiving {n_bytes} bytes")
            return None
        except Exception as e:
            self.logger.error(f"Error receiving data: {e}")
            return None
            
    def _verify_connection(self):
        """Verify connection is alive and stable."""
        try:
            # Try to get peer name to verify socket is connected
            self.socket.getpeername()
            
            # Send a quick ping message
            test_msg = {
                'type': 'connection_test',
                'timestamp': time.time()
            }
            
            # Use atomic send/receive for test
            with self.socket_lock:
                data = json.dumps(test_msg).encode('utf-8')
                length = len(data)
                self.socket.sendall(length.to_bytes(4, byteorder='big') + data)
                
                # Wait for response with short timeout
                self.socket.settimeout(5)
                response = self._receive_exactly(4)
                if not response:
                    return False
                    
                resp_len = int.from_bytes(response, byteorder='big')
                resp_data = self._receive_exactly(resp_len)
                if not resp_data:
                    return False
                    
                # Verify response
                resp = json.loads(resp_data.decode('utf-8'))
                return resp.get('type') == 'connection_test_ack'
                
        except Exception as e:
            self.logger.error(f"Connection verification failed: {e}")
            return False
            
    def _receive_message(self, timeout=30):
        """Enhanced message reception with debugging."""
        self.log(f"Waiting for message with timeout={timeout}")
        self.logger.debug(f"[RECV-WRAP] timeout={timeout}")
        
        message = self.receive_message(timeout=timeout)
        if message:
            self.logger.debug(f"[RECV-WRAP] Received message type={message.get('type')}")
        else:
            self.logger.warning("[RECV-WRAP] No message received")
            
        return message

    def connect_to_server(self, is_reconnect=False):
        """Connect to the server and perform handshake with reconnection support."""
        # If we're already trying to connect, don't start another attempt
        if hasattr(self, '_connecting') and self._connecting:
            return False

        self._connecting = True
        try:
            if self.connected:
                self.disconnect_from_server()
                return False
            
            # Update UI
            if hasattr(self, 'connect_button'):
                self.connect_button.configure(text="Connecting...")
            if hasattr(self, 'status_var'):
                self.status_var.set("Status: Connecting...")
            
            with self.socket_lock:
                # Create new socket
                self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                self.socket.settimeout(self.CLIENT_CONFIG['socket_timeout'])
                
                # Configure socket for optimal performance
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, self.CLIENT_CONFIG['buffer_size'])
                self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, self.CLIENT_CONFIG['buffer_size'])
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                
                # OS-specific socket optimizations
                if hasattr(socket, 'TCP_KEEPIDLE'):
                    self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60)
                if hasattr(socket, 'TCP_KEEPINTVL'):
                    self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
                if hasattr(socket, 'TCP_KEEPCNT'):
                    self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5)
                if hasattr(socket, 'SIO_KEEPALIVE_VALS'):
                    self.socket.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 60*1000, 10*1000))
                
                # Connect to server with retry
                max_connect_retries = self.CLIENT_CONFIG['max_reconnect_attempts']
                connect_retry_delay = 1.0
                last_error = None
                
                for attempt in range(max_connect_retries):
                    try:
                        if attempt > 0:
                            self.logger.info(f"Connection attempt {attempt + 1}/{max_connect_retries}...")
                            backoff = min(30, connect_retry_delay * (self.CLIENT_CONFIG['backoff_factor'] ** attempt))
                            time.sleep(backoff)
                        
                        self.socket.connect((self.CLIENT_CONFIG['host'], self.CLIENT_CONFIG['port']))
                        self.logger.info("Connected to server socket")
                        break
                    except ConnectionRefusedError:
                        last_error = "Connection refused - server may be down"
                        self.logger.warning(f"Connection attempt {attempt + 1} failed: {last_error}")
                        if attempt == max_connect_retries - 1:
                            raise Exception(f"Failed to connect after {max_connect_retries} attempts: {last_error}")
                        continue
                    except Exception as e:
                        last_error = str(e)
                        self.logger.error(f"Connection attempt {attempt + 1} failed: {last_error}")
                        if attempt == max_connect_retries - 1:
                            raise
                        continue
                
                # Perform handshake sequence
                try:
                    handshake_success = self.protocol.perform_handshake_client(self.socket)
                    if not handshake_success:
                        raise Exception("Server did not complete handshake sequence")
                except Exception as e:
                    self.logger.error(f"Handshake failed: {str(e)}")
                    raise Exception(f"Handshake failed: {str(e)}")
                
                self.logger.info("Handshake completed successfully")
                
                # Register with server
                if not self.register_with_server():
                    raise Exception("Failed to register with server")
                
                # Registration handler already updates client configuration (client_id, training params,
                # model config, etc.). Avoid referencing an undefined 'msg' variable here.
                # Any additional post-registration extraction should rely on values set in
                # register_with_server() (e.g., self.client_id, self.local_epochs, self.batch_size).
                
                # Mark as connected
                self.connected = True
                if hasattr(self, 'connect_button'):
                    self.connect_button.configure(text="Disconnect")
                if hasattr(self, 'status_var'):
                    self.status_var.set("Connected to server")
                
                # Start heartbeat
                self.start_heartbeat()
                
                self.logger.info(f"Successfully connected as client {self.client_id}")
                return True
            with self.socket_lock:
                # Create client experiment directory if it doesn't exist
                client_exp_dir = os.path.join("experiments", f"client_{int(time.time())}")
                os.makedirs(client_exp_dir, exist_ok=True)
                
                # Use explicit keywords so mode is set correctly (client) and
                # exp_dir is passed to the right parameter.
                self.protocol = ProtocolHandler(
                    model=self.model,
                    mode="client",
                    logger=self.logger,
                    exp_dir=client_exp_dir
                )

            # Create and configure socket
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            
            # Configure socket for large transfers
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            
            # Set buffer sizes from configuration
            buffer_size = self.CLIENT_CONFIG['buffer_size']
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, buffer_size)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, buffer_size)
            
            # Set timeouts from configuration
            self.socket.settimeout(self.CLIENT_CONFIG['socket_timeout'])
            
            # Configure keepalive settings
            if hasattr(socket, 'TCP_KEEPIDLE'):
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60)
            if hasattr(socket, 'TCP_KEEPINTVL'):
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
            if hasattr(socket, 'TCP_KEEPCNT'):
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5)
            
            # For Windows specific keepalive
            if hasattr(socket, 'SIO_KEEPALIVE_VALS'):
                self.socket.ioctl(socket.SIO_KEEPALIVE_VALS, (1, 60*1000, 10*1000))
                
            # Set timeout for initial connection
            self.socket.settimeout(10)
            
            # Connect to server with retry
            max_connect_retries = self.CLIENT_CONFIG['max_reconnect_attempts']
            connect_retry_delay = 1.0
            last_error = None
            
            for attempt in range(max_connect_retries):
                try:
                    if attempt > 0:
                        self.log(f"Connection attempt {attempt + 1}/{max_connect_retries}...")
                        backoff = min(30, connect_retry_delay * (self.CLIENT_CONFIG['backoff_factor'] ** attempt))
                        time.sleep(backoff)
                    
                    self.socket.connect((self.CLIENT_CONFIG['host'], self.CLIENT_CONFIG['port']))
                    self.log("Connected to server")
                    break
                except Exception as e:
                    last_error = str(e)
                    self.log(f"Connection attempt {attempt + 1} failed: {last_error}")
                    if attempt == max_connect_retries - 1:
                        raise Exception(f"Failed to connect after {max_connect_retries} attempts: {last_error}")
                    continue
            
            # Initialize protocol handler with unique experiment directory
            client_exp_dir = os.path.join("experiments", f"client_{int(time.time())}")
            os.makedirs(client_exp_dir, exist_ok=True)
            self.protocol = ProtocolHandler(
                model=self.model,
                mode="client",
                logger=self.logger,
                exp_dir=client_exp_dir
            )
            self.log("Protocol handler initialized")
            
            # Set socket timeout for handshake
            self.socket.settimeout(10)  # 10 second timeout for handshake
            
            # Perform handshake with more detailed error handling
            try:
                handshake_success = self.protocol.perform_handshake_client(self.socket)
                if not handshake_success:
                    self.log("Handshake failed - no success response from server")
                    raise Exception("Handshake failed - server did not acknowledge")
            except Exception as e:
                self.log(f"Handshake error: {str(e)}")
                raise Exception(f"Handshake failed: {str(e)}")
                
            # Initialize message sequence counter
            self.message_sequence = 0
            
            # Add additional connection verification
            try:
                # Quick connection test
                test_msg = {'type': 'connection_test', 'timestamp': time.time()}
                if not self.protocol.send_message(self.socket, test_msg):
                    raise Exception("Failed to verify connection after handshake")
            except Exception as e:
                self.log(f"Post-handshake verification failed: {str(e)}")
                raise Exception("Connection verification failed after handshake")
            
            # Mark as temporarily connected until registration completes
            self._temp_connected = True
            self.connect_button.configure(text="Connecting...")
            self.status_var.set("Status: Handshake Complete")
            self.log("Handshake successful, registering with server...")
            
            # Register with server
            if not self.register_with_server():
                raise Exception("Failed to register with server")

            # Start heartbeat thread
            self.start_heartbeat_thread()

            # If we have completed training, send the model now
            if hasattr(self, 'training_complete') and self.training_complete:
                self.send_model_to_server()
                
            return True

        except Exception as e:
            error_msg = str(e)
            self.log(f"Connection failed: {error_msg}")
            self.logger.error(f"Connection failed: {error_msg}")
            
            try:
                if hasattr(self, 'socket') and self.socket:
                    self.socket.close()
            except:
                pass
            
            self.connected = False
            self.client_id = None
            self.session_id = None
            
            # Update UI
            if hasattr(self, 'connect_button'):
                self.connect_button.configure(text="Connect")
            if hasattr(self, 'status_var'):
                self.status_var.set("Status: Connection Failed")
            
            # Store error for reconnection handling
            self.connection_error = error_msg
            return False

        finally:
            self._connecting = False
            if not self.connected:
                try:
                    if hasattr(self, 'socket') and self.socket:
                        try:
                            self.socket.shutdown(socket.SHUT_RDWR)
                        except:
                            pass
                        self.socket.close()
                        self.socket = None
                except:
                    pass
                
                self.client_id = None
                self.session_id = None
                
                # Update UI
                if hasattr(self, 'connect_button'):
                    self.connect_button.configure(text="Connect to Server")
                if hasattr(self, 'status_var'):
                    self.status_var.set("Status: Disconnected")
                
                # Clear any training state
                self.current_round = 0
                
                if hasattr(self, 'connection_error'):
                    self.log(f"Disconnected due to error: {self.connection_error}")
                    delattr(self, 'connection_error')
        
    def send_heartbeats(self):
        """Send periodic heartbeats to server."""
        consecutive_failures = 0
        max_failures = 3  # Number of consecutive failures before disconnecting
        
        while self.connected:
            try:
                # Check if heartbeat is suppressed
                if getattr(self, '_suppress_heartbeat', False):
                    self.log("Heartbeat suppressed, waiting...")
                    time.sleep(1)  # Shorter sleep while suppressed
                    continue

                # Prepare heartbeat message
                heartbeat = {
                    'type': 'heartbeat',
                    'client_id': self.client_id,
                    'timestamp': time.time()
                }

                # Send heartbeat with retries
                sent = False
                for attempt in range(2):  # Try twice before counting as a failure
                    try:
                        if self.send_message(heartbeat):
                            sent = True
                            break
                    except Exception as e:
                        if attempt == 0:  # Only log first attempt
                            self.log(f"Heartbeat send attempt {attempt+1} failed: {str(e)}")
                        time.sleep(0.5)  # Brief delay between attempts
                
                if not sent:
                    self.log("Failed to send heartbeat after retries")
                    consecutive_failures += 1
                    if consecutive_failures >= max_failures:
                        self.log("Too many consecutive heartbeat failures")
                        break
                    continue

                # Wait for response with timeout
                response = self.receive_message(timeout=5)  # Shorter timeout
                if not response or response.get('type') != 'heartbeat_response':
                    self.log(f"Invalid heartbeat response: {response.get('type') if response else 'None'}")
                    consecutive_failures += 1
                    if consecutive_failures >= max_failures:
                        self.log("Too many consecutive heartbeat failures")
                        break
                else:
                    # Reset failure counter on success
                    consecutive_failures = 0

                time.sleep(5)  # Regular heartbeat interval
                
            except Exception as e:
                self.log(f"Heartbeat error: {str(e)}")
                consecutive_failures += 1
                if consecutive_failures >= max_failures:
                    self.log("Too many consecutive heartbeat failures")
                    break
                time.sleep(1)  # Brief delay after error
                
        # Only disconnect if we're still connected
        if self.connected:
            self.log("Heartbeat thread stopping, initiating disconnect...")
            self.root.after(0, self.disconnect_from_server)
            
    def start_heartbeat_thread(self):
        """Start the heartbeat thread with proper cleanup of any existing thread."""
        try:
            # Clean up any existing heartbeat thread
            if hasattr(self, 'heartbeat_thread') and self.heartbeat_thread is not None:
                self._heartbeat_active = False
                if self.heartbeat_thread.is_alive():
                    self.heartbeat_thread.stop()
                    self.heartbeat_thread.join(timeout=2.0)
            
            # Reset heartbeat state
            self._suppress_heartbeat = False
            self._heartbeat_active = True
            
            # Start new heartbeat thread
            from client.heartbeat import HeartbeatThread
            self.heartbeat_thread = HeartbeatThread(self, interval=5.0)
            self.heartbeat_thread.start()
            self.log("Started heartbeat thread")
            
        except Exception as e:
            self.log(f"Failed to start heartbeat thread: {str(e)}")
            raise

    def start_heartbeat(self):
        """Compatibility wrapper used by older code paths.

        Some call sites invoke `start_heartbeat()`; the modern implementation is
        `start_heartbeat_thread()`. Provide a thin wrapper to preserve
        backward-compatibility and centralize heartbeat startup logic.
        """
        try:
            self.logger.debug("Invoking start_heartbeat wrapper")
        except Exception:
            pass
        return self.start_heartbeat_thread()

    def disconnect_from_server(self):
        """Disconnect from the server and clean up."""
        # Stop heartbeat thread if running
        if self.heartbeat_thread:
            try:
                # If the thread implements stop(), call it
                if hasattr(self.heartbeat_thread, 'stop'):
                    try:
                        self.heartbeat_thread.stop()
                    except Exception:
                        pass
                else:
                    # Fallback: signal the thread to exit by marking disconnected
                    try:
                        self.connected = False
                    except Exception:
                        pass
                try:
                    self.heartbeat_thread.join(timeout=2)
                except Exception:
                    pass
            finally:
                self.heartbeat_thread = None
                
    def reconnect(self, max_attempts=5):
        """Try to reconnect to the server with exponential backoff."""
        if hasattr(self, '_reconnecting') and self._reconnecting:
            self.log("Already attempting to reconnect...")
            return False
        
        self._reconnecting = True
        try:
            delay = 1.0  # Initial delay in seconds
            for attempt in range(1, max_attempts + 1):
                self.log(f"Reconnection attempt {attempt}/{max_attempts}...")
                
                # Clean up existing socket
                if hasattr(self, 'socket'):
                    try:
                        self.socket.close()
                    except:
                        pass
                
                # Create new socket and attempt connection
                try:
                    self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                    self.socket.settimeout(30)
                    self.socket.connect((self.host, self.port))
                    
                    # Try handshake
                    if self.connect_to_server(is_reconnect=True):
                        self.connected = True
                        self.log("Reconnected successfully")
                        
                        # Restore client state if needed
                        if hasattr(self, 'client_id'):
                            self.send_message({
                                'type': 'reconnect_state',
                                'client_id': self.client_id,
                                'timestamp': time.time()
                            })
                            
                        return True
                except Exception as e:
                    self.log(f"Reconnection attempt {attempt} failed: {str(e)}")
                    self.connected = False
                    
                    if attempt < max_attempts:
                        wait_time = min(30, delay * (2 ** (attempt - 1)))  # Exponential backoff
                        self.log(f"Waiting {wait_time:.1f} seconds before next attempt...")
                        time.sleep(wait_time)
                        
            self.log("All reconnection attempts failed")
            return False
            
        finally:
            self._reconnecting = False
            
        self.connected = False
        if self.socket:
            try:
                # Try to send disconnect message
                disconnect_msg = {
                    'type': MessageType.DISCONNECT.value,
                    'payload': {
                        'client_id': self.client_id,
                        'session_id': self.session_id,
                        'timestamp': time.time()
                    }
                }
                self.send_message(disconnect_msg)
            except Exception as e:
                print(f"Failed to send disconnect message: {str(e)}; sock.fileno={self.socket.fileno()}")
            finally:
                try:
                    self.socket.shutdown(socket.SHUT_RDWR)
                except:
                    pass
                self.socket.close()
                self.socket = None
                
        self.client_id = None
        self.session_id = None
        self.connect_button.configure(text="Connect to Server")
        self.status_var.set("Status: Disconnected")
        self.log("Disconnected from server")
        
    def load_data_dialog(self):
        """Open a file dialog to select and load data"""
        file_path = filedialog.askopenfilename(
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if file_path:
            try:
                # Use the load_data method with the file path
                success = self.load_data(file_path)
                if not success:
                    tk.messagebox.showerror("Error", "Failed to load data")
                    return
                    
                # Validate data dimensions
                expected_dims = (123, 1)  # Expected input shape (features, channels)
                if self.train_data.shape[1:] != expected_dims:
                    error_msg = f"Invalid data dimensions. Expected shape (..., {expected_dims[0]}, {expected_dims[1]}), got {self.train_data.shape}"
                    self.log(error_msg)
                    tk.messagebox.showerror("Error", error_msg)
                    return
                    
                # Initialize model with proper error handling
                input_dim = self.train_data.shape[1]
                self.log(f"Initializing model with input_dim={input_dim}")
                try:
                    self.model = FederatedAutoencoder(
                        input_dim=input_dim,
                        channels=self.train_data.shape[2],
                        latent_dim=32
                    )
                    self.log("Model initialized successfully")
                    
                    # Validate model output shape
                    dummy_input = np.zeros((1, input_dim, self.train_data.shape[2]))
                    dummy_output = self.model.model.predict(dummy_input, verbose=0)
                    if dummy_input.shape != dummy_output.shape:
                        error_msg = f"Model output shape mismatch. Expected {dummy_input.shape}, got {dummy_output.shape}"
                        self.log(error_msg)
                        tk.messagebox.showerror("Error", error_msg)
                        return
                        
                except Exception as e:
                    error_msg = f"Error initializing model: {str(e)}"
                    self.log(error_msg)
                    tk.messagebox.showerror("Error", error_msg)
                    return
                
                # Start training after data is loaded, regardless of connection
                self.start_training()
                    
            except Exception as e:
                self.log(f"Error loading data: {str(e)}")
                
    def preprocess_data(self, data):
        # Implement preprocessing similar to original notebook
        # This is a simplified version - adapt as needed
        if 'label' in data.columns:
            data = data.drop(columns=['label'])
        
        scaler = StandardScaler()
        data_scaled = scaler.fit_transform(data)
        return data_scaled.reshape(-1, data_scaled.shape[1], 1).astype(np.float32)
        
    def initialize_training(self, config):
        """Initialize training state with server configuration."""
        # Update training parameters
        self.current_round = config.get('current_round', 0)
        self.max_rounds = config.get('max_rounds', 50)
        self.local_epochs = config.get('local_epochs', 5)
        self.batch_size = config.get('batch_size', 32)
        self.training_active = True
        
        # Apply any model-specific settings
        model_config = config.get('model_config', {})
        if model_config:
            # Update model hyperparameters if provided
            learning_rate = model_config.get('learning_rate')
            if learning_rate:
                self.model.set_learning_rate(learning_rate)
            
            # Update other model parameters as needed
            optimizer_config = model_config.get('optimizer_config')
            if optimizer_config:
                self.model.update_optimizer(optimizer_config)
        
        # Initialize training metrics storage
        self.training_metrics = {
            'rounds': [],
            'losses': [],
            'best_loss': float('inf')
        }
        
        # Update GUI
        self.log(f"Training initialized: Round {self.current_round}/{self.max_rounds}")
        self.log(f"Local epochs per round: {self.local_epochs}")
        self.log(f"Batch size: {self.batch_size}")
        self.train_status_var.set(f"Training Status: Round {self.current_round}/{self.max_rounds}")
        self.progress_var.set(0)
        
        # Reset best weights
        self.best_weights = None
        
    def start_training(self):
        """Start the local training process."""
        if self.model is None or self.train_data is None:
            self.log("Error: Model and data must be initialized before training")
            return
            
        # Initialize local training parameters
        config = {
            'local_epochs': 1,  # Number of epochs for local training
            'batch_size': 32,   # Local batch size
            'learning_rate': 0.001,  # Local learning rate
            'current_round': 0,
            'max_rounds': 1     # Only one round for local training
        }
        
        # Start local training in a background thread
        def _start_local_training():
            
            try:
                self.log("Starting local training...")
                self.initialize_training(config)
                
                # Train locally
                training_results = self.train_one_round()
                
                if training_results:
                    self.log("Local training completed successfully")
                    self.log(f"Final loss: {training_results['final_loss']:.4f}")
                    
                    # Mark training as complete
                    self.training_complete = True
                    
                    # If connected to server, prepare comprehensive metrics and send update
                    if self.connected:
                        # Calculate and include additional metrics
                        comprehensive_metrics = {
                            'final_loss': training_results['final_loss'],
                            'rounds_completed': self.current_round,
                            'epochs_completed': training_results['epochs_completed'],
                            'samples_trained': training_results.get('samples_trained', 0),
                            'training_details': {
                                'early_stopped': training_results.get('early_stopped', False),
                                'epoch_metrics': training_results.get('epoch_metrics', []),
                                'final_accuracy': training_results.get('accuracy', None),
                                'training_time': time.time() - self._training_start_time if hasattr(self, '_training_start_time') else None
                            },
                            'data_info': {
                                'data_size': len(self.train_data) if hasattr(self, 'train_data') else 0,
                                'batch_size': self.batch_size,
                                'local_epochs': self.local_epochs
                            }
                        }
                        
                        # Attempt to send update with retry logic
                        max_retries = 3
                        for retry in range(max_retries):
                            success = self.send_model_update(comprehensive_metrics)
                            if success:
                                self.log("Successfully sent model update to server")
                                break
                            elif retry < max_retries - 1:
                                self.log(f"Retry {retry + 1} of {max_retries} for sending model update...")
                                time.sleep(1)  # Wait before retry
                            else:
                                self.log("Failed to send model update after all retries")
                    
                self.training_active = False
                self.train_status_var.set("Training Status: Complete")
                self.progress_var.set(100)
                
            except Exception as e:
                self.log(f"Error during local training: {str(e)}")
                self.training_active = False
                self.train_status_var.set("Training Status: Error")
            finally:
                try:
                    self._suppress_heartbeat = False
                except Exception:
                    pass

        # Start training in background thread
        train_thread = threading.Thread(target=_start_local_training)
        train_thread.daemon = True
        train_thread.start()
        
    def training_loop(self):
        """Main training loop handling multiple rounds."""
        try:
            while self.training_active and self.current_round < self.max_rounds:
                # Update progress display
                self.train_status_var.set(f"Training Status: Round {self.current_round + 1}/{self.max_rounds}")
                round_progress = (self.current_round / self.max_rounds) * 100
                self.progress_var.set(round_progress)
                
                # Train for one round
                self.log(f"\nStarting training round {self.current_round + 1}")
                metrics = self.train_one_round()
                
                if not metrics:  # Training failed or stopped
                    break
                    
                self.current_round += 1
                
            self.training_active = False
            self.train_status_var.set("Training Status: Complete")
            self.progress_var.set(100)
            
        except Exception as e:
            self.log(f"Training error: {str(e)}")
            self.training_active = False
            self.train_status_var.set("Training Status: Error")

    def _start_training_with_config(self, config: dict):
        """Initialize training config on the main thread and start the training thread."""
        try:
            if config:
                self.initialize_training(config)

            self.log("Starting federated training...")
            self.training_active = True
            self.current_round = 0

            # Start training thread
            self.training_thread = threading.Thread(target=self.training_loop)
            self.training_thread.daemon = True
            self.training_thread.start()
        except Exception as e:
            self.log(f"Error starting training with config: {e}")
            self.training_active = False
    
    def train_one_round(self):
        """Perform one round of local training."""
        try:
            if not hasattr(self, '_local_losses'):
                self._local_losses = []
                
            if not hasattr(self, 'train_data'):
                self.log("Error: Training data not initialized")
                return False
                
            n_batches = len(self.train_data) // self.batch_size
            log_interval = max(1, n_batches // 10)  # Log roughly 10 times per epoch
            epoch_metrics = []
            
            # Initialize early stopping variables
            best_loss = float('inf')
            patience_counter = 0
            max_patience = 1  # Reduced patience since we're only doing 1 epoch
            
            for epoch in range(self.local_epochs):
                epoch_losses = []
                # Update epoch indicator in UI
                try:
                    self.root.after(0, lambda e=epoch+1: self.local_epoch_var.set(f"Epoch: {e}/{self.local_epochs}"))
                except Exception:
                    pass
                
                for i in range(n_batches):
                    # Get batch and train
                    start_idx = i * self.batch_size
                    end_idx = min((i + 1) * self.batch_size, len(self.train_data))
                    batch = self.train_data[start_idx:end_idx]
                    loss = self.model.train_on_batch(batch)
                    epoch_losses.append(loss)
                    
                    # Update progress in GUI
                    if i % log_interval == 0:
                        avg_loss = np.mean(epoch_losses[-log_interval:])
                        self.log(f"Epoch {epoch+1}, Batch {i+1}/{n_batches}, Loss: {avg_loss:.4f}")
                        progress = ((epoch * n_batches + i) / (self.local_epochs * n_batches)) * 100
                        try:
                            # Schedule UI updates on the main thread
                            self.root.after(0, lambda p=progress: self.progress_var.set(p))
                            self.root.after(0, lambda e=epoch+1: self.train_status_var.set(f"Training Status: Round {self.current_round}, Epoch {e}"))
                        except Exception:
                            pass
                
                # Epoch completed
                avg_epoch_loss = np.mean(epoch_losses)
                # Update local loss and plot (schedule UI updates)
                self._local_losses.append(float(avg_epoch_loss))
                try:
                    self.root.after(0, lambda losses=list(self._local_losses): self._update_loss_plot(losses))
                    self.root.after(0, lambda l=avg_epoch_loss: self.local_loss_var.set(f"Loss: {l:.4f}"))
                except Exception:
                    pass
                self.log(f"Epoch {epoch+1} completed. Average loss: {avg_epoch_loss:.4f}")
                epoch_metrics.append({
                    'loss': float(avg_epoch_loss),
                    'epoch': epoch + 1,
                    'round': self.current_round
                })
                
                # Early stopping check
                if avg_epoch_loss < best_loss:
                    best_loss = avg_epoch_loss
                    patience_counter = 0
                    # Save best weights locally
                    self.best_weights = self.model.get_weights()
                else:
                    patience_counter += 1
                    if patience_counter >= max_patience:
                        self.log("Early stopping triggered - no improvement in loss")
                        # Restore best weights before sending to server
                        if hasattr(self, 'best_weights'):
                            self.model.set_weights(self.best_weights)
                        break
            
            # Prepare training results
            training_results = {
                'final_loss': float(best_loss),
                'epochs_completed': epoch + 1,
                'early_stopped': patience_counter >= max_patience,
                'epoch_metrics': epoch_metrics,
                'samples_trained': len(self.train_data),
                'round': self.current_round
            }

            # Send model update to server with enhanced retry logic
            max_retries = 3
            base_delay = 2.0  # Base delay in seconds
            success = False
            last_error = None
            
            for retry in range(max_retries):
                try:
                    if retry > 0:
                        delay = base_delay * (2 ** (retry - 1))  # Exponential backoff
                        print(f"\n[RETRY] Waiting {delay:.1f}s before attempt {retry + 1}/{max_retries}")
                        time.sleep(delay)
                        
                    print(f"\n[ATTEMPT {retry + 1}/{max_retries}] Sending model update to server...")
                    success = self.send_model_update(training_results)
                    
                    if success:
                        print("[SUCCESS] Model update sent successfully")
                        break
                    else:
                        print("[FAILED] Server did not acknowledge the update")
                        
                except Exception as e:
                    last_error = str(e)
                    print(f"[ERROR] Update attempt {retry + 1} failed: {last_error}")
                    self.logger.exception("Error during model update attempt")
                    
            if not success:
                error_msg = last_error if last_error else "Server did not acknowledge the update"
                print(f"\n[ERROR] Failed to send model update after {max_retries} attempts: {error_msg}")
                raise Exception(f"Model update failed after {max_retries} attempts: {error_msg}")

            # Wait for global model update with enhanced error handling
            print("\n[WAIT] Waiting for global model update...")
            try:
                success, response = self.wait_for_global_update(timeout=60)  # Extended timeout
                if not success:
                    error_msg = response.get('error', 'Timeout waiting for response')
                    print(f"[ERROR] Failed to receive global model update: {error_msg}")
                    raise Exception(f"Global update failed: {error_msg}")
                print("[SUCCESS] Received global model update")

                # Update local model with global weights if provided
                if 'global_weights' in response:
                    try:
                        print("\n[PROCESS] Updating local model with global weights...")
                        weights = response['global_weights']
                        
                        # Validate weights before applying
                        if not isinstance(weights, (list, np.ndarray)) or len(weights) == 0:
                            raise ValueError("Invalid weight format received from server")
                        
                        # Check if shapes match current model
                        current_shapes = [w.shape for w in self.model.get_weights()]
                        new_shapes = [w.shape for w in weights] if isinstance(weights[0], np.ndarray) else None
                        
                        if new_shapes and new_shapes != current_shapes:
                            raise ValueError(f"Weight shapes mismatch. Expected {current_shapes}, got {new_shapes}")
                        
                        self.model.set_weights(weights)
                        print("[SUCCESS] Local model updated with global weights")
                        self.log("Successfully updated local model with global weights")
                        
                    except Exception as e:
                        error_msg = f"Error updating weights: {str(e)}"
                        print(f"[ERROR] {error_msg}")
                        self.logger.exception("Failed to update model with global weights")
                        raise  # Re-raise the exception to be caught by outer try block
            except Exception as e:
                self.log(f"Error in global update process: {str(e)}")
                raise  # Re-raise to be caught by the training_loop

            return training_results
            
        except Exception as e:
            self.log(f"Training error: {str(e)}")
            raise
    def send_model_to_server(self):
        """Send trained model weights to server using chunked transfer for large models.

        Flow:
        - Serialize model weights with pickle (highest protocol)
        - Split into chunks (16MB default)
        - Send each chunk with index/total
        - Request/expect periodic acks to adapt pacing
        - Send final completion message and wait for confirmation
        """
        if not self.connected:
            self.log("Not connected to server")
            return False

        self._suppress_heartbeat = True
        try:
            # Serialize weights efficiently
            weights = [w.tolist() for w in self.model.get_weights()]
            serialized = pickle.dumps(weights, protocol=pickle.HIGHEST_PROTOCOL)

            chunk_size = 16 * 1024 * 1024  # 16MB
            total_size = len(serialized)
            total_chunks = (total_size + chunk_size - 1) // chunk_size

            info_msg = f"Model size: {total_size / (1024**3):.3f} GB -> {total_chunks} chunks of {chunk_size} bytes"
            logger.info(info_msg)
            print(f"[MODEL TRANSFER] {info_msg}")

            # Send chunks sequentially
            for i in range(total_chunks):
                start = i * chunk_size
                end = min(start + chunk_size, total_size)
                chunk = serialized[start:end]

                msg = {
                    'type': 'model_chunk',
                    'timestamp': time.time(),
                    'payload': {
                        'index': i,
                        'total': total_chunks,
                        'chunk': chunk
                    }
                }

                if not self._send_message_with_retry(msg):
                    logger.error(f"Failed to send chunk {i+1}/{total_chunks}")
                    print(f"[CHUNK ERROR] {i+1}/{total_chunks}")
                    return False

                # Print progress to terminal (every chunk)
                if (i + 1) % 1 == 0:
                    print(f"[CHUNK SENT] {i+1}/{total_chunks}")

                # Periodic ack-based pacing (every 10 chunks)
                if i > 0 and i % 10 == 0:
                    ack = self._receive_message(timeout=30)
                    if not ack or ack.get('type') != 'chunk_ack':
                        logger.warning(f"No chunk ack received after chunk {i}")
                        print(f"[CHUNK ACK MISSING] after chunk {i}")
                    else:
                        proc = ack.get('payload', {}).get('processing_time', 0.0)
                        print(f"[CHUNK ACK] chunk={i} processing_time={proc}")
                        time.sleep(min(max(proc * 0.5, 0.05), 0.5))

            # Notify completion
            completion = {'type': 'model_complete', 'timestamp': time.time()}
            if not self._send_message_with_retry(completion):
                logger.error("Failed to send model completion message")
                print("[MODEL COMPLETE ERROR]")
                return False

            # Wait for server final confirmation
            final = self._receive_message(timeout=60)
            if not final or final.get('type') != 'model_complete_ack':
                logger.error("No final confirmation from server")
                print("[MODEL COMPLETE NO ACK]")
                return False

            print("[MODEL TRANSFER COMPLETE] server acknowledged")

            self.log("Model successfully transferred to server")
            return True

        except Exception as e:
            logger.exception("Error in send_model_to_server")
            self.log(f"Failed to send model: {e}")
            return False

        finally:
            self._suppress_heartbeat = False

    def update_transfer_progress(self, progress, size=None, speed=None, time_elapsed=None):
        """Update the transfer progress in the GUI."""
        self.progress_var.set(progress)
        self.progress_label.configure(text=f"{int(progress)}%")
        
        if size:
            self.transfer_size_var.set(f"Size: {size:.2f} MB")
        if speed:
            self.transfer_speed_var.set(f"Speed: {speed:.2f} MB/s")
        if time_elapsed:
            self.transfer_time_var.set(f"Time: {time_elapsed:.1f}s")
            
        # Add color to progress bar based on progress
        style = ttk.Style()
        if progress < 30:
            style.configure("Custom.Horizontal.TProgressbar", background='orange')
        elif progress < 70:
            style.configure("Custom.Horizontal.TProgressbar", background='yellow')
        else:
            style.configure("Custom.Horizontal.TProgressbar", background='green')
            
        self.progress_bar.configure(style="Custom.Horizontal.TProgressbar")
        self.root.update_idletasks()

    def send_model_update(self, metrics=None):
        """Send local model weights and metrics to server efficiently."""
        if not self.connected:
            self.log("Not connected to server", "error")
            self.transfer_status_var.set("Status: Disconnected")
            return False

        self._suppress_heartbeat = True
        timeout = 180  # Increased timeout for large transfers
        try:
            self.transfer_status_var.set("Status: Starting transfer...")
            self.log("\n[MODEL UPDATE] Starting model weight transfer process", "info")
            self.log(f"[INFO] Current Round: {self.current_round}", "info")
            
            # Get weights and convert to more efficient format
            weights = self.model.get_weights()
            print(f"[INFO] Model structure:")
            for i, w in enumerate(weights):
                print(f"  Layer {i+1}: Shape {w.shape}, Type {w.dtype}")
            
            total_params = sum(w.size for w in weights)
            total_size = sum(w.nbytes for w in weights)
            print(f"[INFO] Total parameters: {total_params:,}")
            print(f"[INFO] Original size: {total_size/1024/1024:.2f} MB")
            
            # Optimize weights for transfer
            print("\n[PROCESS] Optimizing weights for transfer...")
            optimized_weights = []
            for w in weights:
                # Convert to float32 for better size/precision balance
                w_float32 = w.astype(np.float32)
                # Convert to list for more efficient serialization
                optimized_weights.append(w_float32.tolist())
            
            print("[PROCESS] Serializing weights...")
            serialization_start = time.time()
            serialized = pickle.dumps({
                'weights': optimized_weights,
                'shape_info': [w.shape for w in weights],
                'dtype': 'float32'
            }, protocol=pickle.HIGHEST_PROTOCOL)
            serialization_time = time.time() - serialization_start
            print(f"[INFO] Serialization completed in {serialization_time:.2f}s")
            print(f"[INFO] Serialized size: {len(serialized)/1024/1024:.2f} MB")
            
            print("\n[PROCESS] Preparing data for transfer...")
            transfer_start = time.time()
            
            try:
                # First try to base64 encode the serialized data
                try:
                    encoded_weights = base64.b64encode(serialized).decode('utf-8')
                    compressed = serialized  # Keep track of actual data for size reporting
                    compression_available = False
                    print("[INFO] Base64 encoding successful")
                except Exception as e:
                    print(f"[ERROR] Base64 encoding failed: {str(e)}")
                    raise
                
                # Then try compression if available
                try:
                    self.log("[PROCESS] Attempting compression...", "info")
                    self.transfer_status_var.set("Status: Optimizing data...")
                    # Try different compression levels and pick the best one
                    compressed_data = serialized
                    best_ratio = 1.0
                    best_level = 0
                    
                    # Update progress for preparation phase (0-25%)
                    self.update_transfer_progress(10)
                    
                    for level in [1, 4, 9]:  # Test fast, medium, and max compression
                        self.update_transfer_progress(10 + level * 5)  # Progress through compression levels
                        try:
                            start = time.time()
                            test_compressed = zlib.compress(serialized, level=level)
                            compress_time = time.time() - start
                            ratio = len(test_compressed) / len(serialized)
                            
                            # Consider compression beneficial if it saves at least 20% and takes reasonable time
                            if ratio < best_ratio and compress_time < 30:
                                compressed_data = test_compressed
                                best_ratio = ratio
                                best_level = level
                                
                            print(f"[INFO] Level {level}: ratio={ratio:.2f}, time={compress_time:.2f}s")
                        except Exception as e:
                            print(f"[WARN] Level {level} compression failed: {str(e)}")
                            continue
                    
                    print(f"[INFO] Selected compression level {best_level} with ratio {best_ratio:.2f}")
                    # Only use compressed data if it's actually smaller
                    if len(compressed_data) < len(serialized):
                        compressed = compressed_data
                        encoded_weights = base64.b64encode(compressed).decode('utf-8')
                        compression_available = True
                        print("[INFO] Compression successful and beneficial")
                    else:
                        print("[INFO] Compression not beneficial, using uncompressed data")
                        compression_available = False
                except (ImportError, NameError, AttributeError) as e:
                    print(f"[WARN] Compression not available: {str(e)}")
                    compression_available = False
                except Exception as e:
                    print(f"[WARN] Compression failed: {str(e)}")
                    compression_available = False
                
                transfer_time = time.time() - transfer_start
                
                # Report transfer statistics
                if compression_available:
                    compression_ratio = len(serialized) / len(compressed)
                    print(f"[INFO] Data preparation completed in {transfer_time:.2f}s")
                    print(f"[INFO] Final size: {len(compressed)/1024/1024:.2f} MB")
                    print(f"[INFO] Compression ratio: {compression_ratio:.2f}x")
                else:
                    print(f"[INFO] Data preparation completed in {transfer_time:.2f}s")
                    print(f"[INFO] Transfer size: {len(compressed)/1024/1024:.2f} MB")
                    print("[INFO] Using uncompressed transfer")
            except Exception as e:
                print(f"[ERROR] Compression failed: {str(e)}")
                # Fall back to sending uncompressed data
                print("[WARN] Falling back to uncompressed transfer...")
                try:
                    encoded_weights = base64.b64encode(serialized).decode('utf-8')
                    compression_time = 0
                    compression_ratio = 1.0
                    compressed = serialized
                    print("[INFO] Uncompressed transfer prepared")
                except Exception as e2:
                    print(f"[ERROR] Even fallback encoding failed: {str(e2)}")
                    raise Exception("Failed to prepare model data for transfer") from e2
            
            # Enhanced metrics for better tracking
            weights_info = {
                'original_size': sum(w.nbytes for w in weights),
                'serialized_size': len(serialized),
                'compressed_size': len(compressed),
                'num_layers': len(weights),
                'serialization_time': serialization_time,
            }
            
            # Add compression info if compression was used
            if compression_available:
                weights_info.update({
                    'compression_ratio': len(serialized) / len(compressed),
                    'compression_time': transfer_time - serialization_time
                })
            else:
                weights_info.update({
                    'compression_ratio': 1.0,
                    'compression_time': 0
                })
            
            enhanced_metrics = {
                **metrics,
                'weights_info': weights_info
            }
            
            # Prepare update message
            update_msg = {
                'type': 'model_update',
                'timestamp': time.time(),
                'payload': {
                    'weights': encoded_weights,
                    'metrics': enhanced_metrics,
                    'round': self.current_round
                }
            }
            
            # Send update with detailed logging and retry logic
            print("\n[PROCESS] Sending model update to server...")
            max_retries = 3
            retry_delay = 5.0  # Increased base delay for large transfers
            
            # Calculate transfer size in MB and GB
            transfer_size_bytes = len(encoded_weights)
            transfer_size_mb = transfer_size_bytes / (1024 * 1024)
            transfer_size_gb = transfer_size_mb / 1024
            
            # Display size in appropriate unit and update GUI
            if transfer_size_gb >= 1:
                size_str = f"{transfer_size_gb:.2f} GB"
                self.transfer_size_var.set(f"Size: {size_str}")
                self.log(f"[INFO] Initiating weight transfer of {size_str}", "info")
            else:
                size_str = f"{transfer_size_mb:.2f} MB"
                self.transfer_size_var.set(f"Size: {size_str}")
                self.log(f"[INFO] Initiating weight transfer of {size_str}", "info")
            
            # Set initial transfer status
            self.transfer_status_var.set("Status: Starting transfer...")
            self.update_transfer_progress(25)  # Preparation phase complete
            
            for retry in range(max_retries):
                try:
                    if retry > 0:
                        delay = retry_delay * (2 ** (retry - 1))  # Exponential backoff
                        print(f"[RETRY] Attempt {retry + 1}/{max_retries} after {delay:.1f}s delay...")
                        time.sleep(delay)
                        
                        # Check connection before retrying
                        if not self.is_connected():
                            print("[RETRY] Attempting to reconnect...")
                            try:
                                self.socket.close()  # Clean up old socket
                            except:
                                pass
                            if not self.connect_to_server():
                                print("[ERROR] Reconnection failed")
                                continue
                    
                    # Calculate adaptive timeout based on size and network conditions
                    base_timeout = 180  # minimum 3 minutes
                    size_timeout = transfer_size_mb * 0.5  # 0.5 second per MB
                    retry_multiplier = 1 + retry * 0.5  # Increase timeout with each retry
                    timeout = max(base_timeout, int(size_timeout * retry_multiplier))
                    
                    # Check connection and reconnect if needed
                    if retry > 0:
                        print("[INFO] Checking connection status...")
                        try:
                            # Send small heartbeat to test connection
                            test_msg = {'type': 'connection_test', 'timestamp': time.time()}
                            if not self.send_message(test_msg, timeout=10):
                                print("[WARN] Connection test failed, attempting reconnect...")
                                self.socket.close()
                                if not self.connect_to_server():
                                    print("[ERROR] Reconnection failed")
                                    continue
                            print("[INFO] Connection verified")
                        except Exception as e:
                            print(f"[WARN] Connection test failed: {e}")
                            try:
                                self.socket.close()
                            except:
                                pass
                            if not self.connect_to_server():
                                print("[ERROR] Reconnection failed")
                                continue
                    
                    self.socket.settimeout(timeout)
                    
                    # Update transfer status display
                    size_display = f"{transfer_size_gb:.2f} GB" if transfer_size_gb >= 1 else f"{transfer_size_mb:.2f} MB"
                    self.transfer_status_var.set("Status: Preparing transfer...")
                    self.transfer_size_var.set(f"Size: {size_display}")
                    self.transfer_time_var.set(f"Time: {timeout}s")
                    self.update_transfer_progress(30)
                    
                    # Log progress
                    self.log(f"[INFO] Starting transfer of {size_display}", "info")
                    
                    # Enable keepalive for long transfers
                    self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
                    if hasattr(socket, 'TCP_KEEPIDLE'):
                        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60)
                    if hasattr(socket, 'TCP_KEEPINTVL'):
                        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
                    if hasattr(socket, 'TCP_KEEPCNT'):
                        self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5)
                    
                    transfer_start = time.time()
                    print(f"[INFO] Starting transfer with {timeout}s timeout...")
                    
                    # Send the update through our protocol handler
                    self.transfer_status_var.set("Status: Transferring data...")
                    self.update_transfer_progress(50)
                    self.log("[PROCESS] Sending model to server...", "info")
                    
                    # Pass the active socket to the protocol helper
                    response = self.protocol.send_model_update(
                        self.socket,
                        round_num=self.current_round,
                        weights=encoded_weights,
                        metrics=enhanced_metrics
                    )
                    
                    if not response:
                        error_msg = f"Failed to send update on attempt {retry + 1}"
                        self.transfer_status_var.set("Status: Transfer failed!")
                        self.log(f"[ERROR] {error_msg}", "error")
                        self.update_transfer_progress(0)
                        
                        # Check if we should wait before next retry
                        if retry < max_retries - 1:
                            wait_time = min(30, retry_delay * (2 ** retry))
                            self.log(f"[INFO] Waiting {wait_time}s before next attempt...", "warning")
                            time.sleep(wait_time)
                        continue
                    
                    transfer_time = time.time() - transfer_start
                    transfer_rate_mb = transfer_size_mb / transfer_time
                    
                    # Calculate progress milestone (75% at successful transfer)
                    self.update_transfer_progress(75)
                    
                    # Update status with transfer rate
                    if transfer_rate_mb >= 1024:
                        rate_display = f"{transfer_rate_mb/1024:.2f} GB/s"
                        success_msg = f"[SUCCESS] Update sent in {transfer_time:.1f}s ({rate_display})"
                        self.transfer_speed_var.set(f"Speed: {rate_display}")
                    else:
                        rate_display = f"{transfer_rate_mb:.2f} MB/s"
                        success_msg = f"[SUCCESS] Update sent in {transfer_time:.1f}s ({rate_display})"
                        self.transfer_speed_var.set(f"Speed: {rate_display}")
                    
                    self.log(success_msg, "success")
                    self.transfer_status_var.set("Status: Transfer successful! ✅")
                    self.transfer_time_var.set(f"Time: {transfer_time:.1f}s")
                    self.update_transfer_progress(100)  # Complete the progress bar
                    
                    # Show success dialog
                    self.show_success_dialog(f"Model Transfer Complete!\n\nSize: {size_display}\nSpeed: {rate_display}\nTime: {transfer_time:.1f}s")
                    
                    # Show success indicator
                    self.show_success_indicator()
                    
                    # Log with appropriate size units
                    if transfer_size_gb >= 1:
                        self.log(f"Model update sent successfully ({transfer_size_gb:.2f} GB @ {transfer_rate_mb/1024:.2f} GB/s)", "success")
                    else:
                        self.log(f"Model update sent successfully ({transfer_size_mb:.1f} MB @ {transfer_rate_mb:.2f} MB/s)", "success")
                    
                    # Remove separate receive step since protocol handler handles it
                    
                    # The protocol handler already checks for acknowledgment
                    # and response status - if response is True, the server acknowledged
                    if response:
                        print("[SUCCESS] Server acknowledged model update")
                        
                        # Log with appropriate size units
                        if transfer_size_gb >= 1:
                            msg = f"Model update sent and acknowledged ({transfer_size_gb:.2f} GB @ {transfer_rate_mb/1024:.2f} GB/s)"
                        else:
                            msg = f"Model update sent and acknowledged ({transfer_size_mb:.1f} MB @ {transfer_rate_mb:.2f} MB/s)"
                        
                        self.log(msg)
                        self._update_transfer_status(status="Transfer Successful!", progress=100)
                        
                        # Show transfer animation
                        try:
                            self.root.after(0, lambda: self._animate_transfer(
                                total_size=transfer_size_bytes,
                                current_size=transfer_size_bytes
                            ))
                        except Exception as e:
                            print(f"[WARN] Animation failed: {str(e)}")
                        
                        # Reset status after a delay
                        self.root.after(3000, self._reset_transfer_display)
                        return True
                    else:
                        print(f"[ERROR] Unexpected response: {response.get('type')}")
                        
                except socket.timeout:
                    print(f"[ERROR] Connection timed out after {timeout}s")
                    self.logger.error("Timeout during model update")
                except ConnectionError as e:
                    print(f"[ERROR] Connection error: {str(e)}")
                    self.logger.exception("Connection error during model update")
                except Exception as e:
                    print(f"[ERROR] Update attempt {retry + 1} failed: {str(e)}")
                    self.logger.exception("Error during model update")
                    if retry == max_retries - 1:
                        raise  # Re-raise on last attempt
            print("\n[ERROR] Model update failed after all retries")
            print("="*50 + "\n")
            return False
            
            # Log full transfer statistics
            stats = {
                'round': self.current_round,
                'original_size_mb': total_size/1024/1024,
                'compressed_size_mb': len(compressed)/1024/1024,
                'compression_ratio': compression_ratio,
                'serialization_time': serialization_time,
                'compression_time': compression_time,
                'transfer_time': transfer_time,
                'total_time': serialization_time + compression_time + transfer_time
            }
            print("\n[STATISTICS] Transfer Summary:")
            for key, value in stats.items():
                print(f"  {key}: {value:.2f}")
            
            return True
            
        except Exception as e:
            print("\n[ERROR] Exception during model update")
            print(f"[ERROR] Type: {type(e).__name__}")
            print(f"[ERROR] Message: {str(e)}")
            print("[ERROR] Traceback:")
            import traceback
            traceback.print_exc()
            print("="*50 + "\n")
            return False
            
            # Use instance logger
            try:
                self.logger.error(f"Error in send_model_update: {str(e)}")
                self.logger.error(traceback.format_exc())
            except Exception as log_error:
                print(f"[ERROR] Failed to write to logger: {str(log_error)}")
            
            self.log(f"Update failed: {str(e)}")
            return False

        finally:
            # always restore heartbeat suppression flag
            try:
                self._suppress_heartbeat = False
            except Exception as e:
                print(f"[WARN] Failed to restore heartbeat flag: {str(e)}")

    def wait_for_global_update(self, timeout=60):
        """Wait for global model update from server."""
        try:
            self.log("Waiting for global model update...")
            print("[WAIT] Expecting global model update...")

            # Use protocol handler to wait for global update
            extended_timeout = max(timeout, 120)  # At least 2 minutes for large models
            print(f"[INFO] Using {extended_timeout}s timeout for model transfer")

            # Try a few times with increasing delays
            max_attempts = 3
            base_delay = 5.0  # Increased base delay for large transfers

            for attempt in range(max_attempts):
                if attempt > 0:
                    delay = base_delay * (2 ** attempt)  # Exponential backoff
                    self.log(f"Retry {attempt+1}/{max_attempts} after {delay:.1f}s delay")
                    print(f"[WAIT] Retry {attempt+1}, delay={delay:.1f}s")
                    time.sleep(delay)

                try:
                    print(f"[WAIT] Attempt {attempt + 1}/{max_attempts}...")
                    if not self.socket:
                        raise ConnectionError("Socket connection lost")
                    response = self.protocol.receive_global_model(self.socket, timeout=extended_timeout)
                    if response:
                        print("[SUCCESS] Received global model update")
                        return True, response
                except Exception as e:
                    print(f"[ERROR] Receive attempt {attempt + 1} failed: {str(e)}")
                    self.logger.exception("Error during model update wait")

                print("[WAIT] No global model update received yet")
                
            self.log("No global model update received in timeout period")
            print("[ERROR] Timeout waiting for global model update")
            return False, None
        except Exception as e:
            error_msg = f"Error waiting for global update: {str(e)}"
            self.log(error_msg)
            print(f"[WAIT ERROR] {error_msg}")
            return False, {"error": str(e)}
            
    def update_training_config(self, config):
        """Update training configuration from server."""
        self.local_epochs = config.get('local_epochs', self.local_epochs)
        self.batch_size = config.get('batch_size', self.batch_size)
        self.max_rounds = config.get('max_rounds', self.max_rounds)

    def show_architecture(self):
        """Show model architecture in a popup window."""
        if not self.model:
            tk.messagebox.showinfo("Model Architecture", "Model not initialized")
            return

        try:
            summary_str = []
            self.model.model.summary(print_fn=lambda s: summary_str.append(s))
            text = '\n'.join(summary_str)
            win = tk.Toplevel(self.root)
            win.title('Model Architecture')
            txt = tk.Text(win, width=80, height=30)
            txt.pack(fill=tk.BOTH, expand=True)
            txt.insert(tk.END, text)
        except Exception as e:
            tk.messagebox.showerror('Error', f'Failed to show architecture: {e}')

    def _update_loss_plot(self, losses):
        """Update matplotlib loss plot with new losses list."""
        try:
            self.loss_line.set_data(list(range(1, len(losses)+1)), losses)
            self.ax.relim()
            self.ax.autoscale_view()
            self.loss_canvas.draw()
        except Exception as e:
            self.log(f"Error updating loss plot: {e}")

    def _update_transfer_status(self, status=None, size=None, rate=None, progress=None, time_remaining=None):
        """Update transfer status display."""
        if status:
            self.transfer_status_var.set(status)
        if size:
            self.transfer_size_var.set(f"Size: {size}")
        if rate:
            self.transfer_rate_var.set(f"Rate: {rate}")
        if time_remaining is not None:
            self.transfer_time_var.set(f"Time: {time_remaining}")
        if progress is not None:
            self.transfer_progress_var.set(progress)
        
        # Update the GUI
        self.root.update_idletasks()

    def _reset_transfer_display(self):
        """Reset transfer display to initial state."""
        self.transfer_status_var.set("No Transfer Active")
        self.transfer_size_var.set("Size: -")
        self.transfer_rate_var.set("Rate: -")
        self.transfer_time_var.set("Time: -")
        self.transfer_progress_var.set(0)
        self.root.update_idletasks()

    def _animate_transfer(self, total_size=None, current_size=None):
        """Animate data transfer between local and global models with progress."""
        try:
            # Calculate progress percentage if sizes are provided
            if total_size and current_size:
                progress = (current_size / total_size) * 100
                self.transfer_progress_var.set(progress)
            
            # Starting position (center of local box)
            x0, y0 = 60, 50  # Center of local box
            x1, y1 = 180, 50  # Center of global box
            steps = 20
            dx = (x1 - x0) / steps
            
            # Create transfer animation dot
            dot = self.transfer_canvas.create_oval(x0-5, y0-5, x0+5, y0+5, fill='#4CAF50', tags='transfer_dot')
            
            # Create pulsing effect
            def pulse(size=1.0, growing=True):
                if not self.transfer_canvas.find_withtag(dot):  # Stop if dot was deleted
                    return
                
                if growing:
                    size += 0.1
                    if size >= 1.3:
                        growing = False
                else:
                    size -= 0.1
                    if size <= 0.7:
                        growing = True
                
                # Update dot size
                cx = x0 + (dx * (steps/2))  # Current x position
                self.transfer_canvas.coords(dot, 
                    cx-5*size, y0-5*size,
                    cx+5*size, y0+5*size
                )
                
                # Continue pulsing
                self.root.after(50, lambda: pulse(size, growing))
            
            # Animate dot movement
            def move_step(i):
                if i >= steps:
                    self.transfer_canvas.delete(dot)
                    return
                
                # Calculate new position
                new_x = x0 + (dx * i)
                self.transfer_canvas.coords(dot, new_x-5, y0-5, new_x+5, y0+5)
                
                # Add trailing effect
                trail = self.transfer_canvas.create_oval(new_x-3, y0-3, new_x+3, y0+3, 
                                                       fill='#81C784', stipple='gray50')
                self.root.after(100, lambda: self.transfer_canvas.delete(trail))
                
                # Schedule next step with slight random variation in timing
                delay = 50 + (random.randint(-10, 10) if i > 0 else 0)
                self.root.after(delay, lambda: move_step(i + 1))
            
            # Start animation
            import random  # Add this at the top of your file if not already present
            move_step(0)
            
        except Exception as e:
            self.log(f"Transfer animation error: {e}")
        
    def log(self, message, tag=None):
        """Add a message to the log with optional color tag."""
        try:
            timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
            def insert_message():
                if tag:
                    self.log_text.insert(tk.END, f"[{timestamp}] ", "")
                    self.log_text.insert(tk.END, f"{message}\n", tag)
                else:
                    self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
                self.log_text.see(tk.END)  # Auto-scroll to the latest message
                
            self.root.after(0, insert_message)  # Schedule GUI-safe insertion
        except Exception:
            # Fallback if root is not available
            try:
                self.log_text.insert(tk.END, f"[{timestamp}] {message}\n")
                self.log_text.see(tk.END)
            except Exception:
                pass

if __name__ == "__main__":
    root = tk.Tk()
    app = ClientGUI(root)
    root.mainloop()