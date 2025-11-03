import socket
import json
import time
import numpy as np
import sys
import os
import zlib
import base64
from tqdm import tqdm

def create_test_data(size_mb):
    """Create test data of specified size in MB."""
    # Create random numpy array
    arr_size = int(size_mb * 1024 * 1024 / 8)  # Convert MB to number of float64 elements
    data = np.random.random(arr_size)
    return data

def compress_and_encode(data):
    """Compress and encode data for transfer."""
    serialized = json.dumps(data.tolist())
    compressed = zlib.compress(serialized.encode('utf-8'), level=4)
    encoded = base64.b64encode(compressed).decode('utf-8')
    return encoded

def send_data(sock, data, chunk_size=1024*1024):
    """Send data in chunks with progress bar."""
    total_size = len(data)
    sent = 0
    
    with tqdm(total=total_size, unit='B', unit_scale=True, desc="Sending") as pbar:
        while sent < total_size:
            chunk_end = min(sent + chunk_size, total_size)
            chunk = data[sent:chunk_end]
            
            try:
                bytes_sent = sock.send(chunk)
                if bytes_sent == 0:
                    raise ConnectionError("Socket connection broken")
                sent += bytes_sent
                pbar.update(bytes_sent)
            except Exception as e:
                print(f"\nError sending chunk: {e}")
                return False
    return True

def test_transfer(size_mb, host='localhost', port=5000):
    """Test transfer of specified size."""
    print(f"\nTesting transfer of {size_mb}MB...")
    
    # Create test data
    print("Creating test data...")
    data = create_test_data(size_mb)
    
    # Compress and encode
    print("Compressing and encoding data...")
    start_time = time.time()
    encoded_data = compress_and_encode(data)
    prep_time = time.time() - start_time
    
    encoded_size_mb = len(encoded_data) / (1024 * 1024)
    print(f"Compressed size: {encoded_size_mb:.2f}MB")
    print(f"Compression ratio: {size_mb/encoded_size_mb:.2f}x")
    print(f"Preparation time: {prep_time:.2f}s")
    
    # Connect and send
    try:
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(max(180, size_mb * 0.5))  # Dynamic timeout
        sock.connect((host, port))
        
        # Send size first
        size_bytes = len(encoded_data).to_bytes(4, byteorder='big')
        sock.sendall(size_bytes)
        
        # Send data
        print("\nSending data...")
        start_time = time.time()
        success = send_data(sock, encoded_data.encode('utf-8'))
        transfer_time = time.time() - start_time
        
        if success:
            transfer_rate = size_mb / transfer_time
            print(f"\nTransfer successful!")
            print(f"Transfer time: {transfer_time:.2f}s")
            print(f"Transfer rate: {transfer_rate:.2f}MB/s")
        else:
            print("\nTransfer failed!")
        
    except Exception as e:
        print(f"\nError during transfer: {e}")
        return False
    finally:
        sock.close()
    
    return success

def main():
    # Test different sizes
    test_sizes = [1, 5, 10, 20, 50, 100]  # MB
    results = []
    
    print("Starting transfer size tests...")
    print("==============================")
    
    for size in test_sizes:
        print(f"\nTesting {size}MB transfer")
        print("-" * 30)
        
        start_time = time.time()
        success = test_transfer(size)
        total_time = time.time() - start_time
        
        results.append({
            'size': size,
            'success': success,
            'time': total_time
        })
        
        print(f"Test complete: {'Success' if success else 'Failed'}")
        print(f"Total time: {total_time:.2f}s")
        print("-" * 30)
        
        if not success:
            print("\nStopping tests due to failure")
            break
        
        # Wait between tests
        time.sleep(2)
    
    # Print summary
    print("\nTest Summary")
    print("============")
    for result in results:
        status = "✓" if result['success'] else "✗"
        print(f"{status} {result['size']:4d}MB - {result['time']:.2f}s")

if __name__ == "__main__":
    main()