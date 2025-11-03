import socket
import time
import threading
import logging
import json
from fl_system.server import FederatedServer
from fl_system.protocol import ProtocolHandler, MessageType
from fl_system.model import FederatedAutoencoder

def setup_logger():
    logger = logging.getLogger('test_protocol')
    logger.setLevel(logging.DEBUG)
    # Clear any existing handlers
    if logger.hasHandlers():
        logger.handlers.clear()
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s'))
    logger.addHandler(handler)
    return logger

def run_server(server, logger):
    try:
        server.start()
        while server.running:
            try:
                client_socket, address = server.server_socket.accept()
                logger.info(f"New connection from {address}")
                client_thread = threading.Thread(target=server.handle_client, args=(client_socket, address))
                client_thread.start()
            except Exception as e:
                logger.error(f"Error accepting connection: {e}")
    except KeyboardInterrupt:
        logger.info("Server shutting down...")
        server.running = False

def send_with_length(socket: socket.socket, data: bytes) -> bool:
    """Send data with length prefix."""
    try:
        length = len(data)
        length_bytes = length.to_bytes(4, byteorder='big')
        socket.sendall(length_bytes + data)
        return True
    except Exception as e:
        print(f"Error sending data: {str(e)}")
        return False

def receive_with_length(socket: socket.socket, timeout: float = 30) -> bytes:
    """Receive data with length prefix."""
    socket.settimeout(timeout)
    
    # Receive length prefix
    length_bytes = b''
    try:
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
        
    except Exception as e:
        print(f"Error receiving data: {str(e)}")
        return None

def test_client(host='localhost', port=5000):
    logger = setup_logger()
    client_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        client_socket.connect((host, port))
        logger.info("Connected to server")
        
        # Wait for handshake init from server
        response_data = receive_with_length(client_socket)
        if response_data:
            response = json.loads(response_data.decode('utf-8'))
            logger.info(f"Handshake init received: {response}")
            
            # Send handshake response
            handshake_response = {
                'type': MessageType.HANDSHAKE_RESPONSE.value,
                'payload': {
                    'client_id': 'test_client_1',
                    'version': '1.0',
                    'metadata': {
                        'device_type': 'test',
                        'capabilities': ['cpu']
                    }
                },
                'timestamp': time.time()
            }
            if send_with_length(client_socket, json.dumps(handshake_response).encode('utf-8')):
                response_data = receive_with_length(client_socket)
                if response_data:
                    response = json.loads(response_data.decode('utf-8'))
                    logger.info(f"Handshake completion received: {response}")
                    session_id = response['payload'].get('session_id')
                    
                    if response['type'] == MessageType.HANDSHAKE_COMPLETE.value and response['payload'].get('status') == 'success':
                        # Proceed with registration immediately after successful handshake
                        register_msg = {
                            'type': MessageType.REGISTER.value,
                            'payload': {
                                'client_id': 'test_client_1',
                                'address': f"{host},{port}",
                                'version': '1.0',
                                'session_id': session_id,
                                'metadata': {
                                    'device_type': 'test',
                                    'capabilities': ['cpu'],
                                    'protocol_version': '1.0'
                                }
                            },
                            'timestamp': time.time()
                        }
                        logger.info("Sending registration request")
                        if send_with_length(client_socket, json.dumps(register_msg).encode('utf-8')):
                            response_data = receive_with_length(client_socket)
                            if response_data:
                                response = json.loads(response_data.decode('utf-8'))
                                logger.info(f"Registration response received: {response}")
                                
                                if 'payload' in response and response['payload'].get('status') == 'success':
                                    client_id = response['payload'].get('client_id')
                                    session_id = response['payload'].get('session_id')
                                    model_config = response['payload'].get('model_config', {})
                                    training_config = response['payload'].get('training_config', {})
                                    logger.info(f"Successfully registered with client_id: {client_id}")
                                    logger.info(f"Model config: {model_config}")
                                    logger.info(f"Training config: {training_config}")
                                    
                                    # Test model initialization
                                    init_msg = {
                                        'type': MessageType.MODEL_INIT.value,
                                        'payload': {
                                            'client_id': client_id,
                                            'session_id': session_id,
                                            'data_info': {
                                                'samples': 1000,
                                                'features': model_config.get('input_dim', 123)
                                            },
                                            'model_info': {
                                                'type': 'autoencoder',
                                                'layers': [model_config.get('input_dim', 123), 64, 32, 64, model_config.get('input_dim', 123)]
                                            }
                                        },
                                        'timestamp': time.time()
                                    }
                                    logger.info("Sending model initialization request")
                                    if send_with_length(client_socket, json.dumps(init_msg).encode('utf-8')):
                                        response_data = receive_with_length(client_socket)
                                        if response_data:
                                            response = json.loads(response_data.decode('utf-8'))
                                            logger.info(f"Model initialization response: {response}")
                                            
                                            # Keep connection alive briefly
                                            time.sleep(2)
                                else:
                                    logger.error(f"Registration failed: {response.get('payload', {}).get('error', 'Unknown error')}")
        
    except Exception as e:
        logger.error(f"Test client error: {e}")
        
    except Exception as e:
        logger.error(f"Client error: {e}")
    finally:
        client_socket.close()

if __name__ == "__main__":
    logger = setup_logger()
    server = FederatedServer(host='localhost', port=5000)
    
    # Start server in a separate thread
    server_thread = threading.Thread(target=run_server, args=(server, logger))
    server_thread.daemon = True
    server_thread.start()
    
    # Give server time to start
    time.sleep(1)
    
    # Run test client
    test_client()
    
    # Clean up
    time.sleep(1)
    server.running = False