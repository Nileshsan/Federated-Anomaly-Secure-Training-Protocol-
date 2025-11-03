import socket
import json
import time
import hashlib
from typing import Dict, Optional

def send_message(self, message, timeout=30):
    """Send a message to the server with timeout and robust error handling."""
    self.socket_lock.acquire()
    try:
        # Set socket timeout
        self.socket.settimeout(timeout)
        
        # Validate socket connection
        if not self.validate_socket():
            raise ConnectionError("Socket validation failed")
            
        # Ensure message has required fields
        if isinstance(message, dict):
            msg_type = message.get('type', 'message')
            payload = message.get('payload', {})
            
            # Validate payload size before serialization
            if isinstance(payload, dict):
                # Check for large binary data in payload
                for key, value in payload.items():
                    if isinstance(value, bytes) and len(value) > 1024*1024:  # 1MB
                        # Convert large binary data to chunked format
                        chunks = []
                        chunk_size = 256 * 1024  # 256KB chunks
                        for i in range(0, len(value), chunk_size):
                            chunks.append(value[i:i + chunk_size])
                        payload[key] = {
                            '_chunked': True,
                            'total_size': len(value),
                            'chunk_size': chunk_size,
                            'num_chunks': len(chunks),
                            'chunks': chunks
                        }
            
            message = {
                'type': msg_type,
                'timestamp': message.get('timestamp', time.time()),
                'payload': payload,
                'client_id': self.client_id,
                'sequence': self.message_sequence,
                'checksum': None  # Will be set after serialization
            }
            self.message_sequence += 1
        
        # Log message being sent
        self.log(f"Sending message type: {message.get('type')}")
        try:
            print(f"[SEND] type={message.get('type')} timestamp={message.get('timestamp')}")
        except Exception:
            pass
        
        # Serialize and validate message
        try:
            # First pass serialization to calculate checksum
            temp_serialized = json.dumps(message, default=str).encode('utf-8')
            message['checksum'] = hashlib.sha256(temp_serialized).hexdigest()
            
            # Final serialization with checksum
            serialized = json.dumps(message, default=str).encode('utf-8')
            msg_size = len(serialized)
            
            if msg_size > 10 * 1024 * 1024:  # 10MB
                self.log(f"Large message ({msg_size/1024/1024:.1f}MB), using chunked transfer")
            else:
                self.log(f"Message serialized, length: {msg_size} bytes")
                
            # Verify serialization is valid UTF-8
            serialized.decode('utf-8')
        except Exception as e:
            self.log(f"Message serialization failed: {str(e)}")
            return False
            
            # Configure socket for optimal reliability
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_KEEPALIVE, 1)
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPIDLE, 30)
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPINTVL, 5)
            self.socket.setsockopt(socket.IPPROTO_TCP, socket.TCP_KEEPCNT, 3)        # For large messages, handle chunked transfer
        try:
            length = len(serialized)
            length_bytes = length.to_bytes(4, byteorder='big')
            
            # For large transfers, send a pre-message to notify server
            if length > 10 * 1024 * 1024:  # 10MB threshold
                try:
                    pre_msg = {
                        'type': 'large_transfer_start',
                        'payload': {
                            'size': length,
                            'msg_type': message['type']
                        }
                    }
                    # Send the pre-message
                    pre_serialized = json.dumps(pre_msg).encode('utf-8')
                    pre_length = len(pre_serialized).to_bytes(4, byteorder='big')
                    self.socket.sendall(pre_length)
                    self.socket.sendall(pre_serialized)
                    
                    # Wait for acknowledgment
                    ack = self.socket.recv(1)
                    if ack != b'\x01':
                        raise ConnectionError("Server did not acknowledge large transfer")
                        
                except Exception as e:
                    self.log(f"Failed to initiate large transfer: {str(e)}")
                    return False
            
            # Send message length
            self.socket.sendall(length_bytes)
            
            # Send message data in chunks for large transfers
            if length > 1024 * 1024:  # 1MB
                chunk_size = 256 * 1024  # 256KB chunks
                sent = 0
                
                for i in range(0, length, chunk_size):
                    chunk = serialized[i:i + chunk_size]
                    self.socket.sendall(chunk)
                    sent += len(chunk)
                    
                    # Update progress if GUI is available
                    try:
                        progress = (sent / length) * 100
                        self.transfer_progress_var.set(progress)
                        self.transfer_status_var.set(f"Sending: {sent}/{length} bytes")
                        self.root.update_idletasks()
                    except Exception:
                        pass
            else:
                # For small messages, send all at once
                self.socket.sendall(serialized)
        
        # If this is a registration message, wait for response
        if message.get('type') == 'register':
            # Wait for registration response
            resp_length_bytes = self.socket.recv(4)
            if not resp_length_bytes:
                raise ConnectionError("Connection closed while waiting for registration response")
            
            resp_length = int.from_bytes(resp_length_bytes, byteorder='big')
            resp_data = self.socket.recv(resp_length)
            
            try:
                resp = json.loads(resp_data.decode('utf-8'))
                if resp.get('type') != 'register_response':
                    raise ConnectionError(f"Unexpected response type: {resp.get('type')}")
                if resp.get('status') != 'success':
                    raise ConnectionError(f"Registration failed: {resp.get('error', 'Unknown error')}")
                    
                # Store received config
                config = resp.get('config', {})
                if config:
                    self.client_id = config.get('client_id')
                    self.max_rounds = config.get('max_rounds', 50)
                    self.local_epochs = config.get('local_epochs', 1)
                    self.batch_size = config.get('batch_size', 32)
                    self.current_round = config.get('current_round', 0)
                    
            except json.JSONDecodeError:
                raise ConnectionError("Invalid registration response format")
                
        self.log("Message sent successfully")
        return True
        
    except Exception as e:
        # Log socket state
        try:
            sock_info = f"sock.fileno={self.socket.fileno()}"
        except Exception:
            sock_info = "sock_info=unavailable"
        
        # Log error details
        error_msg = f"Error in send_message: {str(e)}; {sock_info}"
        self.log(error_msg)
        print(f"[CLIENT SEND ERROR] {error_msg}")
        
        # Log traceback
        try:
            self.logger.exception("Failed to send message")
            import traceback
            traceback.print_exc()
        except Exception:
            pass
        raise  # Re-raise the original exception
        
    finally:
        try:
            self.socket_lock.release()
        except Exception:
            self.log("Warning: Failed to release socket lock")
        
    except Exception as e:
        # Log socket state
        try:
            sock_info = f"sock.fileno={self.socket.fileno()}"
        except Exception:
            sock_info = "sock_info=unavailable"
        
        # Log error details
        error_msg = f"Error in send_message: {str(e)}; {sock_info}"
        self.log(error_msg)
        print(f"[CLIENT SEND ERROR] {error_msg}")
        
        # Log traceback
        try:
            self.logger.exception("Failed to send message")
            import traceback
            traceback.print_exc()
        except Exception:
            pass
        
        return False
        
    finally:
        # Always release the socket lock
        try:
            self.socket_lock.release()
        except Exception:
            pass