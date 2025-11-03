import socket
import threading
import time
from tqdm import tqdm
import struct

def handle_client(client_socket, address):
    """Handle a single client connection."""
    print(f"\nAccepted connection from {address}")
    
    try:
        # Receive chunk size and total size
        header = client_socket.recv(12)
        chunk_size, total_size = struct.unpack('!IQ', header)
        
        print(f"\nReceiving {total_size/1024/1024:.1f}MB with {chunk_size/1024:.0f}KB chunks")
        
        # Receive data with progress tracking
        received = 0
        chunks_received = 0
        start_time = time.time()
        
        with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
            while received < total_size:
                to_receive = min(chunk_size, total_size - received)
                chunk = client_socket.recv(to_receive)
                
                if not chunk:
                    raise ConnectionError("Connection closed by client")
                
                received += len(chunk)
                chunks_received += 1
                pbar.update(len(chunk))
        
        transfer_time = time.time() - start_time
        transfer_rate = (total_size / 1024 / 1024) / transfer_time
        
        print(f"\nTransfer complete:")
        print(f"Time: {transfer_time:.2f}s")
        print(f"Rate: {transfer_rate:.2f}MB/s")
        print(f"Chunks: {chunks_received}")
        
    except Exception as e:
        print(f"\nError handling client: {e}")
    finally:
        client_socket.close()
        print(f"Connection from {address} closed")

def run_server(host='localhost', port=5000):
    """Run test server."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    try:
        server.bind((host, port))
        server.listen(5)
        print(f"Server listening on {host}:{port}")
        
        while True:
            client_sock, address = server.accept()
            client_sock.settimeout(30)
            
            client_thread = threading.Thread(
                target=handle_client,
                args=(client_sock, address)
            )
            client_thread.daemon = True
            client_thread.start()
            
    except KeyboardInterrupt:
        print("\nShutting down server...")
    finally:
        server.close()

if __name__ == "__main__":
    try:
        run_server()
    except KeyboardInterrupt:
        print("\nServer stopped by user")