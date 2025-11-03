import socket
import struct
import time
from tqdm import tqdm

def receive_fixed_size(sock, size):
    """Receive exactly size bytes."""
    data = bytearray()
    while len(data) < size:
        try:
            chunk = sock.recv(size - len(data))
            if not chunk:
                raise ConnectionError("Connection closed by client")
            data.extend(chunk)
        except socket.timeout:
            raise
    return bytes(data)

def clear_socket_buffer(sock):
    """Clear any pending data from socket buffer."""
    sock.settimeout(0.1)
    try:
        while True:
            data = sock.recv(1024)
            if not data:
                break
    except socket.timeout:
        pass
    finally:
        sock.settimeout(10)

def handle_client(sock):
    """Handle a client connection."""
    try:
        # Set TCP_NODELAY and clear buffers
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        clear_socket_buffer(sock)
        
        print("Waiting for client handshake...")
        # Read until newline or timeout
        hello = b''
        while b'\n' not in hello:
            chunk = sock.recv(1)
            if not chunk:
                print("Client closed connection during handshake")
                return False
            hello += chunk
        
        hello = hello.strip()  # Remove newline
        print(f"Received handshake: {hello!r}")
        
        if hello != b'HELLO':
            print(f"Invalid handshake from client: {hello!r}")
            return False
        
        print("Sending READY response...")
        sock.sendall(b'READY')
        
        # Receive test parameters
        print("Waiting for test parameters...")
        header = receive_fixed_size(sock, struct.calcsize('!IQ'))
        chunk_size, total_size = struct.unpack('!IQ', header)
        
        print(f"\nReceiving {total_size/1024/1024:.1f}MB with {chunk_size/1024:.0f}KB chunks")
        
        received = 0
        start_time = time.time()
        
        with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
            while received < total_size:
                try:
                    remaining = total_size - received
                    to_receive = min(chunk_size, remaining)
                    
                    chunk = receive_fixed_size(sock, to_receive)
                    chunk_size = len(chunk)
                    
                    if chunk_size == 0:
                        raise ConnectionError("Connection closed by client")
                    
                    received += chunk_size
                    pbar.update(chunk_size)
                    
                except socket.timeout:
                    print("\nTimeout waiting for data")
                    raise
                except Exception as e:
                    print(f"\nError receiving data: {e}")
                    raise
        
        transfer_time = time.time() - start_time
        transfer_rate = (total_size / 1024 / 1024) / transfer_time
        
        print(f"\nTransfer complete:")
        print(f"Time: {transfer_time:.2f}s")
        print(f"Rate: {transfer_rate:.2f}MB/s")
        
        return True
        
    except Exception as e:
        print(f"\nError handling client: {e}")
        return False

def main():
    # Close any existing connections on the port
    try:
        temp_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        temp_sock.connect(('localhost', 5000))
        temp_sock.close()
    except:
        pass
    
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    server.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    server.bind(('localhost', 5000))
    server.listen(1)
    
    print("Network Test Server")
    print("==================")
    print("Listening on localhost:5000")
    
    try:
        while True:
            print("\nWaiting for client...")
            client_sock, addr = server.accept()
            client_sock.settimeout(10)
            
            print(f"Client connected from {addr[0]}:{addr[1]}")
            
            try:
                handle_client(client_sock)
            except Exception as e:
                print(f"Client handling failed: {e}")
            finally:
                try:
                    client_sock.shutdown(socket.SHUT_RDWR)
                except:
                    pass
                try:
                    client_sock.close()
                except:
                    pass
    
    except KeyboardInterrupt:
        print("\nServer stopped by user")
    finally:
        server.close()

if __name__ == "__main__":
    main()