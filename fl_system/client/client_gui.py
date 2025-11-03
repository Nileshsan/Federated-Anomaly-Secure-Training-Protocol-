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
import logging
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

class ClientGUI:
    def __init__(self, root):
        # Set up TensorFlow configuration
        setup_tensorflow()
        
        # Set up logging
        self.logger = setup_logging('fl_client', 'client.log')
        self.logger.setLevel(logging.DEBUG)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - [%(threadName)s] %(message)s')
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        self.logger.addHandler(console_handler)
        
        # Initialize GUI
        self.root = root
        self.root.title("FL Client Interface")
        
        # Initialize state variables
        self.connected = False
        self.socket = None
        self.protocol = None
        self.socket_lock = threading.Lock()
        self._suppress_heartbeat = threading.Event()
        self._transfer_in_progress = threading.Event()
        self.train_data = None
        self.model = None
        self.heartbeat_thread = None
        self.scaler = StandardScaler()
        
        # Initialize the GUI components
        self.setup_gui()
        
        # Initialize the model
        self._initialize_model()
        
    def setup_gui(self):
        # Apply a clean theme and basic styles
        style = ttk.Style(self.root)
        try:
            style.theme_use('clam')
        except Exception:
            pass

        # Configure window
        self.root.geometry('950x600')
        self.root.minsize(800, 500)
        
        # Main container
        main = ttk.Frame(self.root, padding=12)
        main.grid(row=0, column=0, sticky='nsew')
        self.root.columnconfigure(0, weight=1)
        self.root.rowconfigure(0, weight=1)

        # Left panel (controls and log)
        left = ttk.Frame(main)
        left.grid(row=0, column=0, sticky='nsew', padx=(0, 12))
        main.columnconfigure(0, weight=1)
        left.columnconfigure(0, weight=1)

        # Status and connect button
        status_frame = ttk.Frame(left)
        status_frame.grid(row=0, column=0, sticky='ew')
        status_frame.columnconfigure(0, weight=1)
        
        self.status_var = tk.StringVar(value='Status: Disconnected')
        ttk.Label(status_frame, textvariable=self.status_var).grid(row=0, column=0, sticky='w')
        self.connect_button = ttk.Button(status_frame, text='Connect', command=self.toggle_connection)
        self.connect_button.grid(row=0, column=1, sticky='e')

        # Control buttons
        ctrl_frame = ttk.Frame(left)
        ctrl_frame.grid(row=1, column=0, sticky='ew', pady=(8, 4))
        ttk.Button(ctrl_frame, text='Load Data', command=self.load_data_dialog).grid(row=0, column=0, sticky='w')
        ttk.Button(ctrl_frame, text='Show Architecture', command=self.show_architecture).grid(row=0, column=1, padx=8)

        # Progress bar
        self.progress_var = tk.DoubleVar(value=0.0)
        self.progress_bar = ttk.Progressbar(left, variable=self.progress_var, maximum=100)
        self.progress_bar.grid(row=2, column=0, sticky='ew', pady=(6, 12))

        # Training status
        self.train_status_var = tk.StringVar(value='Training Status: Not Started')
        ttk.Label(left, textvariable=self.train_status_var).grid(row=3, column=0, sticky='w')

        # Log area
        log_frame = ttk.LabelFrame(left, text='Client Log')
        log_frame.grid(row=4, column=0, sticky='nsew', pady=8)
        left.rowconfigure(4, weight=1)
        
        self.log_text = tk.Text(log_frame, height=12, wrap='none')
        scrolly = ttk.Scrollbar(log_frame, orient='vertical', command=self.log_text.yview)
        scrollx = ttk.Scrollbar(log_frame, orient='horizontal', command=self.log_text.xview)
        self.log_text.configure(yscrollcommand=scrolly.set, xscrollcommand=scrollx.set)
        
        self.log_text.grid(row=0, column=0, sticky='nsew')
        scrolly.grid(row=0, column=1, sticky='ns')
        scrollx.grid(row=1, column=0, sticky='ew')
        
        log_frame.columnconfigure(0, weight=1)
        log_frame.rowconfigure(0, weight=1)

        # Right panel (visualizations)
        right = ttk.Frame(main)
        right.grid(row=0, column=1, sticky='n')

        # Training info frame
        info_frame = ttk.LabelFrame(right, text='Local Training', padding=8)
        info_frame.grid(row=0, column=0, sticky='n')
        
        self.local_epoch_var = tk.StringVar(value='Epoch: -')
        ttk.Label(info_frame, textvariable=self.local_epoch_var).grid(row=0, column=0, sticky='w')
        
        self.local_loss_var = tk.StringVar(value='Loss: -')
        ttk.Label(info_frame, textvariable=self.local_loss_var).grid(row=1, column=0, sticky='w')

        # Loss plot
        self.fig, self.ax = plt.subplots(figsize=(5, 3))
        self.ax.set_title('Local Loss')
        self.ax.set_xlabel('Epoch')
        self.ax.set_ylabel('Loss')
        self.loss_line, = self.ax.plot([], [], '-o')
        self.loss_canvas = FigureCanvasTkAgg(self.fig, master=info_frame)
        self.loss_canvas.get_tk_widget().grid(row=2, column=0, pady=6)

        # Transfer status
        trans_frame = ttk.LabelFrame(right, text='Transfer Status', padding=6)
        trans_frame.grid(row=1, column=0, sticky='n', pady=6)
        
        self.transfer_status_var = tk.StringVar(value='No Transfer Active')
        ttk.Label(trans_frame, textvariable=self.transfer_status_var).grid(row=0, column=0, columnspan=2, sticky='w', padx=5)
        
        self.transfer_size_var = tk.StringVar(value='Size: -')
        ttk.Label(trans_frame, textvariable=self.transfer_size_var).grid(row=1, column=0, sticky='w', padx=5)
        
        self.transfer_rate_var = tk.StringVar(value='Rate: -')
        ttk.Label(trans_frame, textvariable=self.transfer_rate_var).grid(row=1, column=1, sticky='w', padx=5)
        
        self.transfer_time_var = tk.StringVar(value='Time: -')
        ttk.Label(trans_frame, textvariable=self.transfer_time_var).grid(row=2, column=0, columnspan=2, sticky='w', padx=5)
        
        # Transfer progress bar
        self.transfer_progress_var = tk.DoubleVar(value=0.0)
        self.transfer_progress = ttk.Progressbar(trans_frame, variable=self.transfer_progress_var, maximum=100)
        self.transfer_progress.grid(row=3, column=0, columnspan=2, sticky='ew', padx=5, pady=5)

        # Transfer animation canvas
        self.transfer_canvas = tk.Canvas(trans_frame, width=240, height=100, bg='white', bd=1, relief='solid')
        self.transfer_canvas.grid(row=4, column=0, columnspan=2, pady=5)
        
        # Draw static elements
        self.transfer_canvas.create_rectangle(10, 30, 110, 70, fill='#d0f0c0', tags='local_box')
        self.transfer_canvas.create_text(60, 50, text='Local', tags='local_text')
        self.transfer_canvas.create_rectangle(130, 30, 230, 70, fill='#f0d0d0', tags='global_box')
        self.transfer_canvas.create_text(180, 50, text='Global', tags='global_text')
        self.transfer_canvas.create_line(110, 50, 130, 50, fill='#808080', width=2, tags='transfer_line')
        self.transfer_canvas.create_oval(115, 45, 125, 55, fill='#4CAF50', tags='transfer_particle', state='hidden')
        
        # Position all frames in the grid
        self.status_frame.grid(row=0, column=0, columnspan=2, sticky="ew", pady=(0, 10))
        self.conn_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        self.model_frame.grid(row=1, column=1, sticky="nsew", padx=5, pady=5)
        self.training_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        self.log_frame.grid(row=3, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        
        # Status indicator and connection info
        status_box = ttk.Frame(self.status_frame, relief="groove", padding=5)
        status_box.grid(row=0, column=0, sticky="ew")
        self.status_frame.grid_columnconfigure(0, weight=1)
        
        ttk.Label(status_box, text="Status:").pack(side="left", padx=(0,5))
        self.status_label = ttk.Label(status_box, text="Disconnected", foreground="red")
        self.status_label.pack(side="left")
        
        self.disconnect_btn = ttk.Button(status_box, text="Disconnect", command=self.disconnect)
        self.disconnect_btn.pack(side="right", padx=(10,0))
        
        # Training controls in training frame
        ttk.Button(self.training_frame, text="Load Data", command=self.load_data).grid(row=0, column=0, padx=5)
        ttk.Button(self.training_frame, text="Show Architecture", command=self.show_architecture).grid(row=0, column=1, padx=5)
        
        # Training status and epoch info
        status_frame = ttk.Frame(self.training_frame)
        status_frame.grid(row=1, column=0, columnspan=2, sticky="ew", pady=10)
        
        ttk.Label(status_frame, text="Epoch:").grid(row=0, column=0, sticky="w")
        self.epoch_label = ttk.Label(status_frame, text="1/1")
        self.epoch_label.grid(row=0, column=1, sticky="w", padx=5)
        
        ttk.Label(status_frame, text="Loss:").grid(row=1, column=0, sticky="w")
        self.loss_label = ttk.Label(status_frame, text="0.5568")
        self.loss_label.grid(row=1, column=1, sticky="w", padx=5)
        
        # Connection panel
        self.conn_frame = ttk.LabelFrame(self.main_container, text="Server Connection", padding="10")
        self.conn_frame.grid(row=1, column=0, sticky="nsew", padx=5, pady=5)
        
        # Connection controls
        ttk.Label(self.conn_frame, text="Server Host:").grid(row=0, column=0, sticky="e", padx=5, pady=5)
        self.host_var = tk.StringVar(value="localhost")
        self.host_entry = ttk.Entry(self.conn_frame, textvariable=self.host_var)
        self.host_entry.grid(row=0, column=1, sticky="ew", padx=5)
        
        ttk.Label(self.conn_frame, text="Port:").grid(row=1, column=0, sticky="e", padx=5, pady=5)
        self.port_var = tk.StringVar(value="5000")
        self.port_entry = ttk.Entry(self.conn_frame, textvariable=self.port_var)
        self.port_entry.grid(row=1, column=1, sticky="ew", padx=5)
        
        self.connect_btn = ttk.Button(self.conn_frame, text="Connect", command=self.connect_to_server)
        self.connect_btn.grid(row=2, column=0, columnspan=2, pady=10)
        
        # Loss Plot
        self.fig, self.ax = plt.subplots(figsize=(6, 4))
        self.ax.set_title('Local Loss')
        self.ax.set_xlabel('Epoch')
        self.ax.set_ylabel('Loss')
        self.canvas = FigureCanvasTkAgg(self.fig, master=self.training_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().grid(row=2, column=0, columnspan=2, pady=10)

        # Transfer Status section
        self.transfer_frame = ttk.LabelFrame(self.training_frame, text="Transfer Status", padding=5)
        self.transfer_frame.grid(row=3, column=0, columnspan=2, sticky="ew", pady=10)

        self.transfer_status = ttk.Label(self.transfer_frame, text="Waiting for Server Response...")
        self.transfer_status.pack(pady=5)

        # Size and rate info
        info_frame = ttk.Frame(self.transfer_frame)
        info_frame.pack(fill="x", padx=5)
        
        ttk.Label(info_frame, text="Size: ").pack(side="left")
        self.size_label = ttk.Label(info_frame, text="3.00 MB")
        self.size_label.pack(side="left", padx=(0,10))
        
        ttk.Label(info_frame, text="Rate: ").pack(side="left")
        self.rate_label = ttk.Label(info_frame, text="256.79 MB/s")
        self.rate_label.pack(side="left")
        
        # Training controls
        ttk.Label(self.model_frame, text="Local Epochs:").grid(row=2, column=0, sticky="w", padx=5, pady=(10,0))
        self.epochs_var = tk.StringVar(value="5")
        ttk.Entry(self.model_frame, textvariable=self.epochs_var, width=10).grid(
            row=2, column=1, sticky="w", padx=5, pady=(10,0))
        
        # Status and logging area
        self.log_frame = ttk.LabelFrame(self.main_container, text="Training Status", padding="10")
        self.log_frame.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        
        self.log_text = tk.Text(self.log_frame, height=10, width=70)
        self.log_text.grid(row=0, column=0, sticky="nsew")
        
        scrollbar = ttk.Scrollbar(self.log_frame, orient="vertical", command=self.log_text.yview)
        scrollbar.grid(row=0, column=1, sticky="ns")
        self.log_text["yscrollcommand"] = scrollbar.set
        
        # Timer
        timer_frame = ttk.Frame(self.transfer_frame)
        timer_frame.pack(fill="x", padx=5, pady=5)
        ttk.Label(timer_frame, text="Time: ").pack(side="left")
        self.timer_label = ttk.Label(timer_frame, text="Completed in 0.0s")
        self.timer_label.pack(side="left")

        # Local/Global indicators
        indicator_frame = ttk.Frame(self.transfer_frame)
        indicator_frame.pack(fill="x", padx=5, pady=5)
        
        self.local_indicator = ttk.Label(indicator_frame, text="Local", background="lightgreen", padding=5)
        self.local_indicator.pack(side="left", padx=5)
        
        self.global_indicator = ttk.Label(indicator_frame, text="Global", background="pink", padding=5)
        self.global_indicator.pack(side="left", padx=5)

        # Logs section
        logs_container = ttk.Frame(self.main_container)
        logs_container.grid(row=2, column=0, columnspan=2, sticky="nsew", padx=5, pady=5)
        self.main_container.grid_rowconfigure(2, weight=1)
        
        # Client Log
        self.client_log_frame = ttk.LabelFrame(logs_container, text="Client Log")
        self.client_log_frame.pack(fill="both", expand=True, side="left", padx=(0,5))
        
        self.client_log = tk.Text(self.client_log_frame, height=10, width=50)
        self.client_log.pack(fill="both", expand=True)
        client_scroll = ttk.Scrollbar(self.client_log_frame, orient="vertical", command=self.client_log.yview)
        client_scroll.pack(side="right", fill="y")
        self.client_log["yscrollcommand"] = client_scroll.set
        
        # Server Log
        self.server_log_frame = ttk.LabelFrame(logs_container, text="Server Log")
        self.server_log_frame.pack(fill="both", expand=True, side="left", padx=(5,0))
        
        self.server_log = tk.Text(self.server_log_frame, height=10, width=50)
        self.server_log.pack(fill="both", expand=True)
        server_scroll = ttk.Scrollbar(self.server_log_frame, orient="vertical", command=self.server_log.yview)
        server_scroll.pack(side="right", fill="y")
        self.server_log["yscrollcommand"] = server_scroll.set
        
        # Configure grid weights
        root.grid_rowconfigure(2, weight=1)  # Make logs section expandable
        root.grid_columnconfigure(0, weight=1)
        
        # Initialize connection state
        self.connected = False
        self.socket = None
        self.protocol = None
        
        # Connection controls
        self.host_var = tk.StringVar(value="localhost")
        self.port_var = tk.StringVar(value="5000")
        
        ttk.Label(self.conn_frame, text="Host:").grid(row=0, column=0, padx=5, pady=2)
        self.host_entry = ttk.Entry(self.conn_frame, textvariable=self.host_var)
        self.host_entry.grid(row=0, column=1, padx=5, pady=2)
        
        ttk.Label(self.conn_frame, text="Port:").grid(row=0, column=2, padx=5, pady=2)
        self.port_entry = ttk.Entry(self.conn_frame, textvariable=self.port_var, width=10)
        self.port_entry.grid(row=0, column=3, padx=5, pady=2)
        
        self.connect_btn = ttk.Button(self.conn_frame, text="Connect", command=self.connect_to_server)
        self.connect_btn.grid(row=0, column=4, padx=5, pady=2)
        
        # Training controls
        self.data_path_var = tk.StringVar()
        ttk.Label(self.training_frame, text="Dataset:").grid(row=0, column=0, padx=5, pady=2)
        self.data_path_entry = ttk.Entry(self.training_frame, textvariable=self.data_path_var, width=50)
        self.data_path_entry.grid(row=0, column=1, padx=5, pady=2)
        
        self.browse_btn = ttk.Button(self.training_frame, text="Browse", command=self.browse_dataset)
        self.browse_btn.grid(row=0, column=2, padx=5, pady=2)
        
        self.train_btn = ttk.Button(self.training_frame, text="Start Training", command=self.start_training)
        self.train_btn.grid(row=1, column=1, padx=5, pady=10)
        self.train_btn["state"] = "disabled"
        
        # Status display
        self.status_text = tk.Text(self.status_frame, height=10, width=60)
        self.status_text.grid(row=0, column=0, padx=5, pady=5)
        self.status_scroll = ttk.Scrollbar(self.status_frame, orient="vertical", command=self.status_text.yview)
        self.status_text.configure(yscrollcommand=self.status_scroll.set)
        self.status_scroll.grid(row=0, column=1, sticky="ns")
        
        # Progress bar
        self.progress_var = tk.DoubleVar()
        self.progress_bar = ttk.Progressbar(self.status_frame, mode='determinate', variable=self.progress_var)
        self.progress_bar.grid(row=1, column=0, columnspan=2, sticky="ew", padx=5, pady=5)
        
        # Configure grid weights
        root.grid_rowconfigure(2, weight=1)
        root.grid_columnconfigure(0, weight=1)
        
        # Connection state
        self.connected = False
        self.socket = None
        self.protocol = None
        self.socket_lock = threading.Lock()  # Add thread synchronization lock
        self._suppress_heartbeat = threading.Event()  # Event for heartbeat suppression
        self._transfer_in_progress = threading.Event()  # Event for tracking active transfers
        self._update_ack_received = threading.Event()  # Event for tracking update acknowledgments
        self._chunk_ack_received = threading.Event()  # Event for tracking chunk acknowledgments
        
        # Message handling setup
        self._message_handlers = {
            MessageType.MODEL_UPDATE_ACK.value: self._handle_model_update_ack,
            MessageType.MODEL_CHUNK_ACK.value: self._handle_chunk_ack,
            MessageType.HEARTBEAT.value: self._handle_heartbeat,
            MessageType.ERROR.value: self._handle_error
        }
        
    def _handle_model_update_ack(self, message):
        """Handle model update acknowledgment from server."""
        try:
            self.logger.debug("[MODEL] Received model update acknowledgment")
            payload = message.get('payload', {})
            status = payload.get('status')
            
            if status == 'ok':
                self.logger.info("[MODEL] Server successfully processed model update")
                self._update_ack_received.set()
            else:
                error = payload.get('error', 'Unknown error')
                self.logger.error(f"[MODEL] Server reported error: {error}")
                
        except Exception as e:
            self.logger.error(f"[MODEL] Error handling update acknowledgment: {str(e)}")
            
    def _handle_chunk_ack(self, message):
        """Handle chunk acknowledgment from server."""
        try:
            self.logger.debug("[CHUNK] Received chunk acknowledgment")
            payload = message.get('payload', {})
            chunk_index = payload.get('index')
            status = payload.get('status')
            
            if status == 'ok':
                self.logger.debug(f"[CHUNK] Server acknowledged chunk {chunk_index}")
                self._chunk_ack_received.set()
            else:
                error = payload.get('error', 'Unknown error')
                self.logger.error(f"[CHUNK] Server reported error for chunk {chunk_index}: {error}")
                
        except Exception as e:
            self.logger.error(f"[CHUNK] Error handling chunk acknowledgment: {str(e)}")
            
    def _handle_heartbeat(self, message):
        """Handle heartbeat response from server."""
        try:
            self.logger.debug("[HEARTBEAT] Received heartbeat response")
            if not self._suppress_heartbeat.is_set():
                self.last_heartbeat_time = time.time()
                
        except Exception as e:
            self.logger.error(f"[HEARTBEAT] Error handling heartbeat: {str(e)}")
            
    def _handle_error(self, message):
        """Handle error message from server."""
        try:
            payload = message.get('payload', {})
            error_msg = payload.get('error', 'Unknown error')
            self.logger.error(f"[ERROR] Received error from server: {error_msg}")
            
            # If we're waiting for acknowledgments, set the events to prevent hanging
            self._update_ack_received.set()
            self._chunk_ack_received.set()
            
            # Update GUI
            self.log(f"Error: {error_msg}")
            
        except Exception as e:
            self.logger.error(f"[ERROR] Error handling error message: {str(e)}")
            
    def connect_to_server(self):
        """Connect to FL server."""
        try:
            host = self.host_var.get()
            port = int(self.port_var.get())
            
            self.log(f"Connecting to server at {host}:{port}...")
            self.connect_btn["state"] = "disabled"
            
            # Create socket connection
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            self.socket.connect((host, port))
            self.connected = True
            
            self.log("Connected successfully!")
            self.connect_btn["text"] = "Disconnect"
            self.connect_btn["state"] = "normal"
            self.train_btn["state"] = "normal"
            
            # Start heartbeat thread
            from .heartbeat import HeartbeatThread
            self.heartbeat = HeartbeatThread(self)
            self.heartbeat.start()
            
        except Exception as e:
            self.log(f"Connection failed: {str(e)}")
            self.connect_btn["state"] = "normal"
            
    def browse_dataset(self):
        """Open file dialog to select dataset."""
        filename = filedialog.askopenfilename(
            title="Select Dataset",
            filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
        )
        if filename:
            self.data_path_var.set(filename)
            self.log(f"Selected dataset: {filename}")
            
    def start_training(self):
        """Start the federated learning training process."""
        try:
            if not self.connected:
                self.log("Error: Not connected to server")
                return
                
            dataset_path = self.data_path_var.get()
            if not dataset_path:
                self.log("Error: No dataset selected")
                return
                
            self.train_btn["state"] = "disabled"
            self.log("Starting training process...")
            
            # Start training in a separate thread
            training_thread = threading.Thread(target=self._training_worker, args=(dataset_path,))
            training_thread.daemon = True
            training_thread.start()
            
        except Exception as e:
            self.log(f"Error starting training: {str(e)}")
            self.train_btn["state"] = "normal"
            
    def log(self, message):
        """Add message to status text widget."""
        try:
            self.status_text.insert(tk.END, f"{message}\n")
            self.status_text.see(tk.END)
        except Exception as e:
            print(f"Error logging to GUI: {str(e)}")
            
    def update_progress(self, value):
        """Update progress bar value."""
        try:
            self.progress_var.set(value)
            self.root.update_idletasks()
        except Exception as e:
            print(f"Error updating progress: {str(e)}")
        
    def receive_message(self, timeout=30, expected_type=None, skip_heartbeats=False):
        """
        Receive a message from the server with optional type filtering.
        
        Args:
            timeout: Socket timeout in seconds
            expected_type: If provided, skip messages that don't match this type
            skip_heartbeats: If True, automatically skip heartbeat responses
        """
        max_skips = 20  # Maximum heartbeat responses to skip
        skipped = 0
        
        while skipped < max_skips:
            try:
                with self.socket_lock:
                    self.socket.settimeout(timeout)
                    
                    # Receive message length (4 bytes)
                    length_bytes = b''
                    while len(length_bytes) < 4:
                        chunk = self.socket.recv(4 - len(length_bytes))
                        if not chunk:
                            self.logger.error("Connection closed")
                            return None
                        length_bytes += chunk

                    message_length = int.from_bytes(length_bytes, byteorder='big')
                    
                    # Receive message payload
                    message_bytes = b''
                    while len(message_bytes) < message_length:
                        remaining = message_length - len(message_bytes)
                        chunk = self.socket.recv(min(8192, remaining))
                        if not chunk:
                            self.logger.error("Connection closed during receive")
                            return None
                        message_bytes += chunk
                        
                    # Parse message
                    message = json.loads(message_bytes.decode('utf-8'))
                    msg_type = message.get('type')
                    
                    # Handle message type filtering
                    if skip_heartbeats and msg_type == 'heartbeat_response':
                        self.logger.debug(f"Skipped heartbeat response ({skipped+1}/{max_skips})")
                        skipped += 1
                        continue
                        
                    if expected_type and msg_type != expected_type:
                        if msg_type == 'heartbeat_response':
                            self.logger.debug(f"Skipped heartbeat (expecting {expected_type})")
                            skipped += 1
                            continue
                        else:
                            self.logger.warning(f"Warning: Got {msg_type}, expected {expected_type}")
                    
                    # Valid message received
                    self.logger.info(f"Received: {msg_type}")
                    return message
                    
            except socket.timeout:
                self.logger.error(f"Timeout after {timeout}s (skipped {skipped} heartbeats)")
                return None
            except json.JSONDecodeError as e:
                self.logger.error(f"JSON decode error: {e}")
                return None
            except Exception as e:
                self.logger.error(f"Receive error: {e}")
                return None
        
        self.logger.error(f"Too many skipped messages ({skipped})")
        return None
        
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
        """Send local model weights to server."""
        try:
            if not self.is_connected():
                return False
                
            # Get model weights and biases
            weights = self.model.get_weights()
            
            # Suppress heartbeat during model transfer
            self._suppress_heartbeat = True
            
            try:
                # Serialize weights
                serialized = pickle.dumps(weights)
                chunk_size = 4 * 1024 * 1024  # 4MB chunks
                total_chunks = (len(serialized) + chunk_size - 1) // chunk_size
                
                # Update transfer status in GUI
                self.transfer_status_var.set("Preparing Model Update")
                self.transfer_size_var.set(f"Size: {len(serialized) / (1024*1024):.2f} MB")
                self.transfer_progress_var.set(0)
                self.root.update_idletasks()
                
                # Configure socket for large transfer
                with self.socket_lock:
                    self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 8388608)  # 8MB send buffer
                    self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
                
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
                            'samples_trained': len(self.train_data) if hasattr(self, 'train_data') else 0,
                            'timestamp': time.time()
                        }
                    }
                }
                
                # Send init message with retry and wait for acknowledgment
                success = False
                for attempt in range(3):
                    if self.protocol.send_message(self.socket, init_msg):
                        # Wait for acknowledgment
                        response = self.protocol.receive_message(self.socket)
                        if response and response.get('type') == MessageType.MODEL_UPDATE_ACK.value:
                            expected_chunks = response.get('payload', {}).get('expected_chunks')
                            if expected_chunks != total_chunks:
                                raise ValueError(f"Server expects {expected_chunks} chunks, but we have {total_chunks}")
                            success = True
                            break
                    if attempt < 2:
                        time.sleep(1)
                        
                if not success:
                    raise Exception("Failed to send model update init message or receive acknowledgment")
                
                # Initialize transfer tracking
                start_time = time.time()
                bytes_sent = 0
                self.transfer_status_var.set("Sending Model Update")
                
                # Send chunks with progress tracking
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
                    
                    # Send chunk with retry logic
                    retries = 3
                    for attempt in range(retries):
                        if self.protocol.send_message(self.socket, chunk_msg):
                            # Wait for acknowledgment
                            success, ack = self.protocol.receive_message(self.socket)
                            if success and ack.get('type') == 'chunk_ack':
                                break
                        if attempt == retries - 1:
                            raise Exception(f"Failed to send/confirm chunk {i+1}/{total_chunks}")
                        time.sleep(1)
                    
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
                
                # Wait for final model update acknowledgment
                success, response = self.protocol.receive_message(self.socket)
                if not success or response.get('type') != 'model_update_ack':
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
        """Check if client is connected."""
        return self.connected and hasattr(self, 'socket')
            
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
                'type': 'register',
                'payload': {
                    'client_type': 'training',
                    'capabilities': {
                        'training': True,
                        'data_loading': True
                    }
                }
            }
            
            # Send registration
            if not self.protocol.send_message(self.socket, registration):
                raise ConnectionError("Failed to send registration message")
                
            # Wait for response
            success, response = self.protocol.receive_message(self.socket)
            if not success or not response:
                raise ConnectionError(f"Failed to receive registration response: {response.get('error', 'Unknown error')}")
                
            if response.get('type') != 'register_response':
                raise ConnectionError(f"Invalid registration response type: {response.get('type')}")
                
            # Check registration status
            if response.get('status') != 'success':
                raise ConnectionError(f"Registration failed: {response.get('error', 'Unknown error')}")
                
            # Extract config from response
            config = response.get('config', {})
            if not config:
                raise ValueError("No configuration in registration response")
                
            # Store client ID and other config
            self.client_id = config.get('client_id')
            if not self.client_id:
                raise ValueError("No client ID in registration response")
                
            # Update training parameters from server config
            self.max_rounds = config.get('max_rounds', self.max_rounds)
            self.local_epochs = config.get('local_epochs', self.local_epochs)
            self.batch_size = config.get('batch_size', self.batch_size)
            self.current_round = config.get('current_round', 0)
                
            self.log(f"Registered with server as client {self.client_id}")
            return True
            
        except Exception as e:
            self.log(f"Registration failed: {str(e)}")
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
            
    def send_message(self, message, timeout=None):
        """Send a message to the server with optional timeout and proper socket management.
        
        Args:
            message: The message to send (dict with type and payload, or message type string)
            timeout: Optional timeout in seconds
            
        Returns:
            bool: True if message was sent successfully, False otherwise
        """
        try:
            if not self.connected or not self.socket:
                self.logger.warning("Cannot send message - not connected")
                return False
                
            # Set socket timeout if specified
            if timeout:
                self.socket.settimeout(timeout)
                
            with self.socket_lock:
                try:
                    # Use protocol handler to send the message
                    success = self.protocol.send_message(self.socket, message)
                    
                    if not success:
                        self.logger.warning("Failed to send message")
                        return False
                        
                    return True
                    
                finally:
                    # Reset socket timeout to default
                    if timeout:
                        self.socket.settimeout(None)
                
        except Exception as e:
            self.logger.error(f"Error sending message: {str(e)}")
            return False
            
    def load_data(self, file_path=None):
        """Load and preprocess training data."""
        try:
            if file_path is None:
                file_path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), 
                                       'modelling', 'cleaned_dataset.csv')
            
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
        # Initialize state variables first
        self.model = None
        self.train_data = None
        self.training_active = False
        self._local_losses = []
        self.client_id = None
        self.session_id = None
        self.current_round = 0
        self.max_rounds = 50
        self.local_epochs = 1
        self.batch_size = 32
        self.message_sequence = 0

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
        """Receive a message from the server with timeout."""
        try:
            # Ensure only one thread receives at a time
            self.socket_lock.acquire()
            # Set socket timeout
            self.socket.settimeout(timeout)
            self.log("Waiting for server response...")
            print("[RECV] Waiting for server response...")
            
            # Receive message length first (4 bytes)
            length_bytes = b''
            while len(length_bytes) < 4:
                chunk = self.socket.recv(4 - len(length_bytes))
                if not chunk:
                    self.log("Connection closed by server while receiving length")
                    try:
                        self.socket_lock.release()
                    except Exception:
                        pass
                    return None
                length_bytes += chunk

            message_length = int.from_bytes(length_bytes, byteorder='big')
            self.log(f"Receiving message of length: {message_length} bytes")
            print(f"[RECV] incoming_length={message_length}")

            # Receive the actual message
            message_bytes = b''
            while len(message_bytes) < message_length:
                remaining = message_length - len(message_bytes)
                chunk = self.socket.recv(min(8192, remaining))
                if not chunk:
                    self.log("Connection closed by server while receiving message")
                    try:
                        self.socket_lock.release()
                    except Exception:
                        pass
                    return None
                message_bytes += chunk
                
            self.log("Message received completely")

            # Deserialize message
            try:
                message = json.loads(message_bytes.decode('utf-8'))
                self.log(f"Received message type: {message.get('type')}")
                print(f"[RECV] type={message.get('type')} payload_keys={list(message.get('payload', {}).keys())}")
                return message
            except json.JSONDecodeError as e:
                self.log(f"Failed to decode JSON message: {str(e)}")
                return None
            except Exception as e:
                self.log(f"Error processing received message: {str(e)}")
                return None
            finally:
                try:
                    self.socket_lock.release()
                except Exception:
                    pass

        except socket.timeout:
            self.log("Timeout while receiving message")
            try:
                self.socket_lock.release()
            except Exception:
                pass
            return None
        except Exception as e:
            self.log(f"Error in receive_message: {str(e)}")
            try:
                self.socket_lock.release()
            except Exception:
                pass
            return None
                
            # Deserialize message
            try:
                message = json.loads(message_bytes.decode('utf-8'))
                return message
            except Exception as e:
                self.log(f"Failed to parse message: {str(e)}")
                return None
                
        except socket.timeout:
            self.log("Timeout while receiving message")
            return None
        except Exception as e:
            self.log(f"Error in receive_message: {str(e)}")
            return None
            
            # Receive length prefix
            length_data = self.socket.recv(4)
            if not length_data:
                return None
                
            message_length = int.from_bytes(length_data, byteorder='big')
            
            # Receive message data
            message_data = b""
            while len(message_data) < message_length:
                chunk = self.socket.recv(min(4096, message_length - len(message_data)))
                if not chunk:
                    return None
                message_data += chunk
                
            # Parse message
            return json.loads(message_data.decode())
            
        except Exception as e:
            self.log(f"Error receiving message: {str(e)}")
            return None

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

    def _receive_message(self, timeout=30):
        """Wrapper around receive_message with terminal prints."""
        self.log(f"Waiting for message with timeout={timeout}")
        print(f"[RECV-WRAP] timeout={timeout}")
        return self.receive_message(timeout=timeout)

    def connect_to_server(self):
        """Connect to the server and perform handshake."""
        if self.connected:
            self.disconnect_from_server()
            return

        # Reset connection state
        self.connected = False
        self._suppress_heartbeat = False
        self._heartbeat_active = False

        try:
            # Create socket
            self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
            
            # Configure socket for large transfers
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            # Increase buffer sizes for better throughput
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 4194304)  # 4MB receive buffer
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_SNDBUF, 4194304)  # 4MB send buffer
            # Configure keepalive settings
            if hasattr(socket, 'TCP_KEEPIDLE'):
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 60)
            if hasattr(socket, 'TCP_KEEPINTVL'):
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 10)
            if hasattr(socket, 'TCP_KEEPCNT'):
                self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 5)
            
            # Connect to server
            self.socket.connect((self.host_var.get(), int(self.port_var.get())))
            
            # Initialize protocol handler with client experiment directory
            client_exp_dir = os.path.join("experiments", f"client_{int(time.time())}")
            os.makedirs(client_exp_dir, exist_ok=True)
            self.protocol = ProtocolHandler(model=None, exp_dir=client_exp_dir, logger=self.logger)
            
            # Perform handshake
            if not self.protocol.perform_handshake_client(self.socket):
                raise Exception("Handshake failed")
                
            # Initialize message sequence counter
            self.message_sequence = 0
                
            self.connected = True
            self.connect_button.configure(text="Disconnect")
            self.status_var.set("Status: Connected")
            self.log("Connected to server successfully")
            
            # Register with server
            if not self.register_with_server():
                raise Exception("Failed to register with server")

            # Start heartbeat thread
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

                # If we have completed training, send the model now
                if hasattr(self, 'training_complete') and self.training_complete:
                    self.send_model_to_server()
            except Exception as e:
                self.log(f"Failed to start heartbeat thread: {str(e)}")
                raise
                
        except Exception as e:
            self.log(f"Connection failed: {str(e)}")
            try:
                if self.socket:
                    self.socket.close()
            except:
                pass
            self.socket = None
            self.connected = False
            self.connect_button.configure(text="Connect to Server")
            self.status_var.set("Status: Disconnected")
            self.log(f"Disconnected due to error: {str(e)}")
        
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
            tk.messagebox.showerror("Training Error", "Model and data must be initialized first")
            return

        if self.training_active:
            self.log("Training already in progress")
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

    def send_model_update(self, metrics):
        """Send local model weights and metrics to server efficiently."""
        if not self.connected:
            self.log("Not connected to server")
            print("[ERROR] Cannot send model update: Not connected to server")
            return False

        self._suppress_heartbeat = True
        print("\n[SYNC] Heartbeat suppressed for model transfer")
        timeout = 180  # Increased timeout for large transfers
        max_retries = 3
        try:
            print("\n" + "="*50)
            print("[MODEL UPDATE] Starting model weight transfer process")
            print(f"[INFO] Current Round: {self.current_round}")
            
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
                    print("[PROCESS] Attempting compression...")
                    # Try different compression levels and pick the best one
                    compressed_data = serialized
                    best_ratio = 1.0
                    best_level = 0
                    
                    for level in [1, 4, 9]:  # Test fast, medium, and max compression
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
            
            print("\n[PROCESS] Sending model update to server...")
            
            # Prepare model update message
            update_msg = {
                'type': 'model_update',
                'timestamp': time.time(),
                'payload': {
                    'weights': base64.b64encode(compressed).decode('utf-8'),
                    'metrics': {
                        **metrics,
                        'original_size': sum(w.nbytes for w in weights),
                        'serialized_size': len(serialized),
                        'compressed_size': len(compressed),
                        'compression_ratio': len(serialized) / len(compressed) if compression_available else 1.0,
                        'serialization_time': serialization_time,
                        'compression_time': transfer_time - serialization_time if compression_available else 0
                    }
                }
            }
            
            print(f"\n[INFO] Initiating weight transfer of {len(compressed)/1024/1024:.2f} MB...")
            
            for retry in range(max_retries):
                try:
                    print(f"[INFO] Starting transfer with {timeout}s timeout...")
                    if not self.send_message(update_msg):
                        print(f"[ERROR] Failed to send on attempt {retry+1}")
                        continue
                    
                    print("[WAIT] Waiting for model_update_ack (skipping heartbeats)...")
                    
                    # ✅ KEY FIX: Skip heartbeat responses while waiting for ack
                    response = self.receive_message(
                        timeout=60,
                        expected_type='model_update_ack',
                        skip_heartbeats=True
                    )
                    
                    if not response:
                        print("[ERROR] No response received")
                        continue
                    
                    if response.get('type') == 'model_update_ack':
                        status = response.get('payload', {}).get('status')
                        if status == 'ok':
                            print("[SUCCESS] Model update acknowledged!")
                            self.logger.info("Model update successful")
                            return True
                        else:
                            print(f"[ERROR] Server returned status: {status}")
                            
                except Exception as e:
                    print(f"[ERROR] Attempt {retry+1} exception: {e}")
                    self.logger.exception("Model update error")
                    
                if retry < max_retries - 1:
                    wait_time = 5.0 * (retry + 1)  # Exponential backoff
                    print(f"[RETRY] Waiting {wait_time}s before attempt {retry+2}/{max_retries}")
                    time.sleep(wait_time)
            
            print("[FAILED] All retry attempts exhausted")
            return False
            
        except Exception as e:
            print(f"[ERROR] Fatal error in model update: {str(e)}")
            self.logger.exception("Fatal error during model update")
            return False
            
        finally:
            # Always restore heartbeat
            self._suppress_heartbeat = False
            print("[SYNC] Heartbeat restored\n")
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
            
            # Display size in appropriate unit
            if transfer_size_gb >= 1:
                print(f"\n[INFO] Initiating weight transfer of {transfer_size_gb:.2f} GB...")
            else:
                print(f"\n[INFO] Initiating weight transfer of {transfer_size_mb:.2f} MB...")
            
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
                    self._update_transfer_status(
                        status="Preparing Transfer...",
                        size=size_display,
                        time_remaining=f"Timeout: {timeout}s",
                        progress=0
                    )
                    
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
                    
                    # Send the message with extended timeout and update progress
                    self._update_transfer_status(status="Transferring Data...", progress=10)
                    if not self.send_message(update_msg, timeout=timeout):
                        print(f"[ERROR] Failed to send update on attempt {retry + 1}")
                        self._update_transfer_status(status="Transfer Failed!", progress=0)
                        # Check if we should wait before next retry
                        if retry < max_retries - 1:
                            wait_time = min(30, retry_delay * (2 ** retry))
                            print(f"[INFO] Waiting {wait_time}s before next attempt...")
                            time.sleep(wait_time)
                        continue
                    
                    transfer_time = time.time() - transfer_start
                    transfer_rate_mb = transfer_size_mb / transfer_time
                    
                    # Update status with transfer rate
                    if transfer_rate_mb >= 1024:
                        rate_display = f"{transfer_rate_mb/1024:.2f} GB/s"
                        print(f"[SUCCESS] Update sent in {transfer_time:.1f}s ({transfer_rate_mb/1024:.2f} GB/s)")
                    else:
                        rate_display = f"{transfer_rate_mb:.2f} MB/s"
                        print(f"[SUCCESS] Update sent in {transfer_time:.1f}s ({transfer_rate_mb:.2f} MB/s)")
                    
                    self._update_transfer_status(
                        status="Transfer Complete!",
                        rate=rate_display,
                        time_remaining=f"Completed in {transfer_time:.1f}s",
                        progress=100
                    )
                    
                    self._update_transfer_status(status="Waiting for Server Response...", progress=90)
                    print("[INFO] Waiting for server response...")
                    response = self.receive_message(timeout=60)  # Shorter timeout for ack
                    
                    if not response:
                        print("[ERROR] No response from server")
                        self._update_transfer_status(status="No Server Response", progress=0)
                        continue
                    
                    if response.get('type') == 'model_update_ack' and response.get('payload', {}).get('status') == 'ok':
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
            try:
                try:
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
                    print("[INFO] Heartbeat suppression flag restored")
                except Exception as e:
                    print(f"[WARN] Failed to restore heartbeat flag: {str(e)}")

    def wait_for_global_update(self, timeout=60):
        """Wait for global model update from server."""
        try:
            self.log("Waiting for global model update...")
            print("[WAIT] Expecting global_model response...")
            
            # Use a longer timeout for large model transfers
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
                    response = self.receive_message(timeout=extended_timeout)
                    if response and response.get('type') == 'model_update_ack':
                        print("[SUCCESS] Received model update acknowledgment")
                        return True, response
                    elif response and response.get('type') == 'global_model':
                        print("[SUCCESS] Received global model update")
                        return True, response
                    elif response:
                        print(f"[WARN] Unexpected response type: {response.get('type')}")
                except Exception as e:
                    print(f"[ERROR] Receive attempt {attempt + 1} failed: {str(e)}")
                    self.logger.exception("Error during model update wait")
                
                if not response:
                    self.log("No response in timeout period")
                    print("[WAIT] Timeout waiting for response")
                    continue
                    
                msg_type = response.get('type')
                print(f"[WAIT] Received message type={msg_type}")
                
                if msg_type == 'global_model':
                    self.log("Received global model update")
                    print("[WAIT] Got global_model response")
                    return True, response.get('payload', {})
                elif msg_type == 'training_complete':
                    self.log("Training completed by server")
                    self.training_active = False
                    return True, {'training_complete': True}
                else:
                    self.log(f"Unexpected message type: {msg_type}")
                    print(f"[WAIT] Unexpected type={msg_type}")
                    continue  # Try again if we have attempts left
            
            # If we get here, we exhausted all retries
            self.log("Failed to get global model update after all retries")
            return False, {"error": "Max retries exceeded waiting for global_model"}
                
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
        if not hasattr(self, 'model'):
            tk.messagebox.showinfo("Model Architecture", "Model not initialized")
            return

        try:
            # Create popup window
            popup = tk.Toplevel(self.root)
            popup.title("Model Architecture")
            popup.geometry("600x400")
            
            # Add text widget with scrollbar
            text_widget = tk.Text(popup, wrap=tk.WORD)
            scrollbar = ttk.Scrollbar(popup, orient="vertical", command=text_widget.yview)
            text_widget.configure(yscrollcommand=scrollbar.set)
            
            # Pack widgets
            text_widget.pack(side="left", fill="both", expand=True)
            scrollbar.pack(side="right", fill="y")
            
            # Get model summary
            import io
            buffer = io.StringIO()
            self.model.summary(print_fn=lambda x: buffer.write(x + '\n'))
            
            # Insert summary into text widget
            text_widget.insert("1.0", buffer.getvalue())
            text_widget.config(state="disabled")  # Make read-only
            
        except Exception as e:
            tk.messagebox.showerror("Error", f"Failed to show model architecture: {str(e)}")
            
    def load_data(self):
        """Load training data."""
        try:
            filename = filedialog.askopenfilename(
                title="Select Training Data",
                filetypes=[("CSV files", "*.csv"), ("All files", "*.*")]
            )
            if filename:
                self.log_to_client(f"Loading data from {filename}")
                # Add your data loading logic here
        except Exception as e:
            self.log_to_client(f"Error loading data: {str(e)}")
                
    def disconnect(self):
        """Disconnect from the server."""
        if self.connected:
            self.socket.close()
            self.connected = False
            self.status_label.configure(text="Disconnected", foreground="red")
            self.disconnect_btn["state"] = "disabled"
            self.log_to_client("Disconnected from server")
            
    def log_to_client(self, message):
        """Add message to client log."""
        self.client_log.insert(tk.END, f"{message}\n")
        self.client_log.see(tk.END)
        
    def log_to_server(self, message):
        """Add message to server log."""
        self.server_log.insert(tk.END, f"{message}\n")
        self.server_log.see(tk.END)
        
    def update_loss_plot(self, epoch, loss):
        """Update the loss plot."""
        self.ax.clear()
        self.ax.set_title('Local Loss')
        self.ax.set_xlabel('Epoch')
        self.ax.set_ylabel('Loss')
        self.ax.scatter(epoch, loss)
        self.canvas.draw()
        
    def update_transfer_status(self, status, size=None, rate=None, time=None):
        """Update transfer status display."""
        self.transfer_status["text"] = status
        if size:
            self.size_label["text"] = f"{size:.2f} MB"
        if rate:
            self.rate_label["text"] = f"{rate:.2f} MB/s"
        if time:
            self.timer_label["text"] = f"Completed in {time:.1f}s"
if __name__ == "__main__":
    root = tk.Tk()
    root.geometry("800x600")  # Set initial window size
    
    # Configure style
    style = ttk.Style()
    style.configure('TLabel', font=('Helvetica', 10))
    style.configure('TButton', font=('Helvetica', 10))
    
    app = ClientGUI(root)
    root.mainloop()

    def _update_loss_plot(self, losses):
        """Update matplotlib loss plot with new losses list."""
        try:
            if not losses:
                return
                
            # Update plot data
            self.loss_line.set_data(list(range(1, len(losses)+1)), losses)
            
            # Update axes limits
            self.ax.relim()
            self.ax.autoscale_view()
            
            # Update epoch and loss display
            latest_loss = losses[-1]
            self.local_epoch_var.set(f"Epoch: {len(losses)}")
            self.local_loss_var.set(f"Loss: {latest_loss:.4f}")
            
            # Redraw canvas
            self.loss_canvas.draw()
            
            # Update training status
            self.train_status_var.set(f"Training Status: Epoch {len(losses)}, Loss: {latest_loss:.4f}")
            
        except Exception as e:
            self.log(f"Error updating loss plot: {str(e)}")

    def _update_transfer_status(self, status=None, size=None, rate=None, progress=None, time_remaining=None):
        """Update transfer status display."""
        try:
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
                if progress > 0:
                    self.transfer_canvas.itemconfigure('transfer_particle', state='normal')
                else:
                    self.transfer_canvas.itemconfigure('transfer_particle', state='hidden')
            
            # Update the GUI
            self.root.update_idletasks()
        except Exception as e:
            self.log(f"Error updating transfer status: {str(e)}")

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
            # Update progress bar
            if total_size and current_size:
                progress = (current_size / total_size) * 100
                self.transfer_progress_var.set(progress)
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
        
    def log(self, message):
        try:
            # Schedule GUI-safe insertion
            self.root.after(0, lambda msg=message: (self.log_text.insert(tk.END, f"{msg}\n"), self.log_text.see(tk.END)))
        except Exception:
            # Fallback if root is not available
            try:
                self.log_text.insert(tk.END, f"{message}\n")
                self.log_text.see(tk.END)
            except Exception:
                pass

if __name__ == "__main__":
    root = tk.Tk()
    app = ClientGUI(root)
    root.mainloop()