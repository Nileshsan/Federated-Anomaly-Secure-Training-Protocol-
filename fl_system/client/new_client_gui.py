import tkinter as tk
from tkinter import ttk, filedialog, messagebox
import numpy as np
import socket
import json
import threading
import pandas as pd
from sklearn.preprocessing import StandardScaler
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
from fl_system.protocol import ProtocolHandler, MessageType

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
        self.setup_gui()
        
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
        
        # Initialize model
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

    def _initialize_model(self):
        try:
            self.model = FederatedAutoencoder(input_dim=123, channels=1)
            self.logger.info("Model initialized successfully")
        except Exception as e:
            self.logger.error(f"Error initializing model: {str(e)}")
            self.model = None

    def toggle_connection(self):
        if not self.connected:
            self.connect_to_server()
        else:
            self.disconnect_from_server()

    def connect_to_server(self):
        # Implementation of connect_to_server method
        pass

    def disconnect_from_server(self):
        # Implementation of disconnect_from_server method
        pass

    def load_data_dialog(self):
        # Implementation of load_data_dialog method
        pass

    def show_architecture(self):
        # Implementation of show_architecture method
        pass

    def log(self, message):
        try:
            self.root.after(0, lambda msg=message: (
                self.log_text.insert(tk.END, f"{msg}\n"),
                self.log_text.see(tk.END)
            ))
        except Exception:
            pass

if __name__ == "__main__":
    root = tk.Tk()
    app = ClientGUI(root)
    root.mainloop()