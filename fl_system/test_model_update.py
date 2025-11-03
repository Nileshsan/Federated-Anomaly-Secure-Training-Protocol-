import os
import sys
import time
import numpy as np
import logging
import socket
import json
import base64
import zlib
import pickle

# Add the fl_system directory to the path for imports
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import from fl_system
from fl_system.protocol import ProtocolHandler, MessageType

def setup_logging():
    logger = logging.getLogger('test_client')
    logger.setLevel(logging.DEBUG)
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    return logger

def create_dummy_weights():
    """Create some dummy model weights for testing"""
    return {
        'layer1': np.random.randn(3, 1, 64).astype(np.float32),
        'layer2': np.random.randn(64, 512).astype(np.float32),
        'layer3': np.random.randn(512, 256).astype(np.float32)
    }

def compress_weights(weights, protocol):
    """Compress weights for transfer (no encryption, that's handled by send_model_update)"""
    # Pickle weights
    pickled = pickle.dumps(weights)
    # Compress
    compressed = zlib.compress(pickled)
    return compressed

def main():
    logger = setup_logging()
    logger.info("Starting model update test")
    
    # Configure socket timeout
    socket.setdefaulttimeout(30)
    
    # Find latest experiment directory
    exp_base = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'experiments')
    exp_dirs = [d for d in os.listdir(exp_base) if d.startswith('experiment_')]
    if not exp_dirs:
        raise ValueError("No experiment directories found. Make sure the server is running first.")
    latest_exp = max(exp_dirs)
    exp_dir = os.path.join(exp_base, latest_exp)
    
    if not os.path.exists(exp_dir):
        raise ValueError(f"Server experiment directory {exp_dir} does not exist. Make sure the server is running first.")
    
    # Initialize protocol handler
    protocol = ProtocolHandler(model=None, mode="client", logger=logger, exp_dir=exp_dir)
    
    try:
        # Connect to server using a single persistent connection
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.connect(('localhost', 5000))
        logger.info("Connected to server")
        
        # Perform handshake and registration
        if not protocol.perform_handshake_client(sock):
            logger.error("Handshake failed")
            return
        logger.info("Handshake completed successfully")
        
        # Register with server
        register_msg = {
            'type': MessageType.REGISTER.value,
            'payload': {
                'client_info': {
                    'type': 'test_client',
                    'capabilities': ['model_update', 'compression']
                }
            },
            'timestamp': time.time()
        }
        if not protocol.send_message(sock, register_msg):
            logger.error("Registration failed")
            return
            
        # Wait for registration response
        success, response = protocol.receive_message(sock)
        if not success or response.get('type') != MessageType.REGISTER_RESPONSE.value:
            logger.error("Registration response failed")
            return
        if response.get('payload', {}).get('status') != 'success':
            logger.error(f"Registration failed: {response.get('payload', {}).get('error')}")
            return
        logger.info("Registration completed successfully")
        
        # Create dummy weights
        weights = create_dummy_weights()
        logger.info("Created dummy weights with shapes:")
        for key, arr in weights.items():
            logger.info(f"  {key}: {arr.shape}")
        
        # Only compress weights - send_model_update will handle encryption
        compressed_weights = compress_weights(weights, protocol)
        logger.info(f"Compressed weights size: {len(compressed_weights)/1024:.2f} KB")
        
        # Try to send update
        logger.info("Attempting to send model update...")
        success = protocol.send_model_update(
            sock=sock,
            round_num=1,
            weights=compressed_weights,
            metrics={'test_loss': 0.5, 'test_accuracy': 0.95}
        )
        
        if success:
            logger.info("Model update sent and acknowledged successfully!")
            
            # Send proper disconnect message
            disconnect_msg = {
                'type': MessageType.DISCONNECT.value,
                'payload': {'reason': 'Test complete'},
                'timestamp': time.time()
            }
            protocol.send_message(sock, disconnect_msg)
            time.sleep(0.1)  # Give time for the message to be sent
        else:
            logger.error("Failed to send model update")
            
    except Exception as e:
        logger.error(f"Test failed with error: {str(e)}")
    finally:
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except:
            pass
        sock.close()

if __name__ == "__main__":
    main()