import socket
import time
import os
from tqdm import tqdm
import struct

# Test configurations
CHUNK_SIZES = [
    (32 * 1024, "32KB"),    # Start with smaller chunks
    (64 * 1024, "64KB"),
    (128 * 1024, "128KB"),
    (256 * 1024, "256KB")
]

TEST_SIZE = 5 * 1024 * 1024  # 5MB total size for initial testing

def create_test_data(size_bytes):
    """Create random test data in chunks to handle memory better."""
    print(f"Creating {size_bytes/1024/1024:.1f}MB test data...")
    return os.urandom(size_bytes)

def test_connection(sock):
    """Test if connection is still alive."""
    try:
        sock.settimeout(2)
        sock.send(b'\x00')
        return True
    except:
        return False
    finally:
        sock.settimeout(10)

def send_with_retry(sock, data, max_retries=3):
    """Send data with retry mechanism."""
    for retry in range(max_retries):
        try:
            if retry > 0:
                if not test_connection(sock):
                    raise ConnectionError("Connection lost")
                time.sleep(retry * 0.5)
            return sock.send(data)
        except socket.timeout:
            print(f"\nTimeout on attempt {retry + 1}")
            continue
        except Exception as e:
            print(f"\nError on attempt {retry + 1}: {e}")
            if retry == max_retries - 1:
                raise
    return 0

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

def establish_connection():
    """Establish connection with handshake."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.settimeout(10)
    sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
    sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    
    print("Connecting to server...")
    sock.connect(('localhost', 5000))
    
    try:
        # Clear any pending data
        clear_socket_buffer(sock)
        
        # Initial handshake
        print("Sending handshake...")
        sock.sendall(b'HELLO\n')  # Add newline for better framing
        
        print("Waiting for server response...")
        response = sock.recv(5)
        print(f"Server response: {response!r}")
        
        if not response:
            raise ConnectionError("Server closed connection during handshake")
        if response != b'READY':
            raise ConnectionError(f"Unexpected server response: {response!r}")
        
        print("Handshake successful")
        return sock
        
    except socket.timeout:
        sock.close()
        raise ConnectionError("Timeout waiting for server response")
    except Exception as e:
        sock.close()
        raise

def test_chunk_size(chunk_size, chunk_name):
    """Test transfer with specific chunk size."""
    print(f"\nTesting {chunk_name} chunks")
    print("-" * 40)
    
    # Create test data
    data = create_test_data(TEST_SIZE)
    
    sock = None
    try:
        sock = establish_connection()
        
        # Send test parameters and wait for acknowledgment
        header = struct.pack('!IQ', chunk_size, len(data))
        sock.sendall(header)
        
        # Small delay to ensure server is ready
        time.sleep(0.1)
        
        # Send data
        sent = 0
        start_time = time.time()
        chunks_sent = 0
        
        with tqdm(total=len(data), unit='B', unit_scale=True) as pbar:
            while sent < len(data):
                end = min(sent + chunk_size, len(data))
                chunk = data[sent:end]
                
                try:
                    bytes_sent = send_with_retry(sock, chunk)
                    if bytes_sent == 0:
                        raise ConnectionError("Connection broken")
                    
                    sent += bytes_sent
                    chunks_sent += 1
                    pbar.update(bytes_sent)
                    
                    # Small delay between chunks
                    time.sleep(0.001)
                    
                except Exception as e:
                    print(f"\nFatal error: {e}")
                    return False
        
        transfer_time = time.time() - start_time
        transfer_rate = (len(data) / 1024 / 1024) / transfer_time
        
        print(f"\nResults:")
        print(f"Time: {transfer_time:.2f}s")
        print(f"Rate: {transfer_rate:.2f}MB/s")
        print(f"Chunks: {chunks_sent}")
        
        return True
        
    except Exception as e:
        print(f"\nTest failed: {e}")
        return False
    finally:
        if sock:
            try:
                sock.shutdown(socket.SHUT_RDWR)
            except:
                pass
            try:
                sock.close()
            except:
                pass
        time.sleep(1)  # Wait before next test

def main():
    print("Network Transfer Test")
    print("===================")
    print(f"Test size: {TEST_SIZE/1024/1024:.1f}MB")
    print(f"Start time: {time.strftime('%H:%M:%S')}\n")
    
    results = []
    
    for chunk_size, chunk_name in CHUNK_SIZES:
        success = test_chunk_size(chunk_size, chunk_name)
        results.append((chunk_name, success))
        
        if not success:
            print(f"\nStopping tests at {chunk_name}")
            break
        
        print("\nWaiting before next test...")
        time.sleep(2)
    
    print("\nTest Summary")
    print("============")
    for name, success in results:
        status = "✓" if success else "✗"
        print(f"{status} {name:>6} chunks")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTest stopped by user")
    except Exception as e:
        print(f"Fatal error: {e}")