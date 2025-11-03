import socket
import threading
import time
from tqdm import tqdm

def handle_client(client_socket, address):
    """Handle a single client connection."""
    print(f"\nAccepted connection from {address}")
    
    try:
        # First receive the size
        size_bytes = client_socket.recv(4)
        if not size_bytes:
            print("Client disconnected before sending size")
            return
            
        size = int.from_bytes(size_bytes, byteorder='big')
        print(f"Expecting {size/1024/1024:.2f}MB of data")
        
        # Receive data with progress bar
        received = 0
        start_time = time.time()
        
        with tqdm(total=size, unit='B', unit_scale=True, desc="Receiving") as pbar:
            while received < size:
                chunk = client_socket.recv(min(size - received, 1024*1024))
                if not chunk:
                    print("\nClient disconnected during transfer")
                    return
                    
                chunk_size = len(chunk)
                received += chunk_size
                pbar.update(chunk_size)
        
        transfer_time = time.time() - start_time
        transfer_rate = (size / 1024 / 1024) / transfer_time
        
        print(f"\nTransfer complete!")
        print(f"Received {received/1024/1024:.2f}MB in {transfer_time:.2f}s")
        print(f"Transfer rate: {transfer_rate:.2f}MB/s")
        
    except Exception as e:
        print(f"\nError handling client: {e}")
    finally:
        client_socket.close()
        print(f"Connection from {address} closed")

def run_server(host='localhost', port=5000):
    """Run the test server."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    try:
        server.bind((host, port))
        server.listen(5)
        print(f"Server listening on {host}:{port}")
        
        while True:
            client_sock, address = server.accept()
            client_thread = threading.Thread(
                target=handle_client,
                args=(client_sock, address)
            )
            client_thread.start()
            
    except KeyboardInterrupt:
        print("\nShutting down server...")
    except Exception as e:
        print(f"Server error: {e}")
    finally:
        server.close()

if __name__ == "__main__":
    run_server()