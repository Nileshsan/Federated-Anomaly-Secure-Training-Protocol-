import socket
import json
import time
import numpy as np
import sys
import os
import zlib
import base64
from tqdm import tqdm
import struct

CHUNK_SIZES = [
    (1024 * 1024, "1MB"),
    (2 * 1024 * 1024, "2MB"),
    (4 * 1024 * 1024, "4MB"),
    (8 * 1024 * 1024, "8MB")
]

def create_test_data(size_bytes):
    """Create random test data."""
    return os.urandom(size_bytes)

def test_chunk_size(chunk_size, chunk_name, total_size=50*1024*1024):
    """Test transfer with specific chunk size."""
    print(f"\nTesting chunk size: {chunk_name}")
    print("-" * 40)
    
    # Create test data
    data = create_test_data(total_size)
    print(f"Created test data: {len(data)/1024/1024:.1f}MB")
    
    try:
        # Connect to server
        sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        sock.settimeout(30)
        sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        sock.connect(('localhost', 5000))
        
        # Send size header
        size_header = struct.pack('!IQ', chunk_size, len(data))
        sock.sendall(size_header)
        
        # Send data in chunks
        sent = 0
        start_time = time.time()
        chunks_sent = 0
        failed_chunks = 0
        
        with tqdm(total=len(data), unit='B', unit_scale=True) as pbar:
            while sent < len(data):
                try:
                    end = min(sent + chunk_size, len(data))
                    chunk = data[sent:end]
                    sock.sendall(chunk)
                    
                    chunk_size_sent = len(chunk)
                    sent += chunk_size_sent
                    chunks_sent += 1
                    pbar.update(chunk_size_sent)
                    
                except socket.timeout:
                    print(f"\nTimeout sending chunk {chunks_sent}")
                    failed_chunks += 1
                    if failed_chunks > 3:
                        raise Exception("Too many failed chunks")
                    continue
                    
                except Exception as e:
                    print(f"\nError sending chunk {chunks_sent}: {e}")
                    return False
        
        transfer_time = time.time() - start_time
        transfer_rate = (len(data) / 1024 / 1024) / transfer_time
        
        print(f"\nResults for {chunk_name} chunks:")
        print(f"Transfer time: {transfer_time:.2f}s")
        print(f"Transfer rate: {transfer_rate:.2f}MB/s")
        print(f"Chunks sent: {chunks_sent}")
        print(f"Failed chunks: {failed_chunks}")
        
        return True
        
    except Exception as e:
        print(f"\nTest failed: {e}")
        return False
    finally:
        try:
            sock.close()
        except:
            pass

def main():
    print("Testing different chunk sizes")
    print("============================")
    print(f"Total test size: 50MB")
    print(f"Start time: {time.strftime('%H:%M:%S')}\n")
    
    results = []
    
    for chunk_size, chunk_name in CHUNK_SIZES:
        success = test_chunk_size(chunk_size, chunk_name)
        results.append((chunk_name, success))
        
        if not success:
            print(f"\nTest failed at {chunk_name} chunks")
            break
            
        time.sleep(2)  # Wait between tests
    
    print("\nTest Summary")
    print("============")
    for name, success in results:
        status = "✓" if success else "✗"
        print(f"{status} {name:>4} chunks")

if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\nTest stopped by user")
    except Exception as e:
        print(f"Fatal error: {e}")