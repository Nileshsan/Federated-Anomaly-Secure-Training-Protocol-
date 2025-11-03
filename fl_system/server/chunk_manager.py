"""Chunk management system for handling model transfers."""
import threading
import time
import hashlib
import pickle
import os
import logging
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass

logger = logging.getLogger('fl_server')

@dataclass
class ChunkInfo:
    index: int
    data: bytes
    checksum: str
    timestamp: float

class ChunkManager:
    def __init__(self, recovery_dir: str):
        self.lock = threading.Lock()
        self.recovery_dir = recovery_dir
        self.transfers: Dict[str, Dict[int, ChunkInfo]] = {}
        self.metadata: Dict[str, dict] = {}
        
    def start_transfer(self, client_id: str, total_chunks: int, total_size: int):
        """Initialize a new chunk transfer."""
        with self.lock:
            if client_id in self.transfers:
                # Save partial transfer for recovery if needed
                self._save_partial_transfer(client_id)
            
            self.transfers[client_id] = {}
            self.metadata[client_id] = {
                'total_chunks': total_chunks,
                'total_size': total_size,
                'start_time': time.time(),
                'last_chunk_time': time.time()
            }
            logger.info(f"Starting new transfer for {client_id}: {total_chunks} chunks, {total_size} bytes")
            
    def add_chunk(self, client_id: str, chunk_index: int, chunk_data: bytes, checksum: str) -> bool:
        """Add a chunk to an ongoing transfer."""
        with self.lock:
            if client_id not in self.transfers or client_id not in self.metadata:
                logger.error(f"No active transfer for client {client_id}")
                return False
                
            # Verify chunk
            if not self._verify_chunk(chunk_data, checksum):
                logger.error(f"Chunk {chunk_index} verification failed for {client_id}")
                return False
                
            # Store chunk
            self.transfers[client_id][chunk_index] = ChunkInfo(
                index=chunk_index,
                data=chunk_data,
                checksum=checksum,
                timestamp=time.time()
            )
            
            # Update metadata
            self.metadata[client_id]['last_chunk_time'] = time.time()
            
            # Check if transfer is complete
            if self.is_transfer_complete(client_id):
                logger.info(f"Transfer complete for {client_id}")
                
            return True
            
    def is_transfer_complete(self, client_id: str) -> bool:
        """Check if all chunks have been received for a transfer."""
        with self.lock:
            if client_id not in self.transfers or client_id not in self.metadata:
                return False
                
            expected_chunks = self.metadata[client_id]['total_chunks']
            received_chunks = len(self.transfers[client_id])
            
            return received_chunks == expected_chunks
            
    def get_missing_chunks(self, client_id: str) -> List[int]:
        """Get list of missing chunk indices."""
        with self.lock:
            if client_id not in self.transfers or client_id not in self.metadata:
                return []
                
            expected_chunks = set(range(self.metadata[client_id]['total_chunks']))
            received_chunks = set(self.transfers[client_id].keys())
            
            return sorted(expected_chunks - received_chunks)
            
    def assemble_model(self, client_id: str) -> Tuple[Optional[bytes], Optional[str]]:
        """Assemble complete model from chunks."""
        with self.lock:
            if not self.is_transfer_complete(client_id):
                return None, "Transfer not complete"
                
            try:
                # Sort chunks by index
                sorted_chunks = sorted(
                    self.transfers[client_id].values(),
                    key=lambda x: x.index
                )
                
                # Concatenate chunk data
                model_bytes = bytearray()
                for chunk in sorted_chunks:
                    model_bytes.extend(chunk.data)
                    
                # Verify total size
                if len(model_bytes) != self.metadata[client_id]['total_size']:
                    return None, "Size mismatch in assembled model"
                    
                return bytes(model_bytes), None
                
            except Exception as e:
                logger.error(f"Error assembling model for {client_id}: {str(e)}")
                return None, str(e)
                
    def _verify_chunk(self, chunk_data: bytes, checksum: str) -> bool:
        """Verify chunk integrity using checksum."""
        computed_hash = hashlib.sha256(chunk_data).hexdigest()
        return computed_hash == checksum
        
    def _save_partial_transfer(self, client_id: str):
        """Save partial transfer to disk for recovery."""
        try:
            save_path = os.path.join(
                self.recovery_dir,
                f"partial_transfer_{client_id}_{int(time.time())}.pkl"
            )
            with open(save_path, 'wb') as f:
                pickle.dump({
                    'transfers': self.transfers[client_id],
                    'metadata': self.metadata[client_id]
                }, f)
        except Exception as e:
            logger.error(f"Error saving partial transfer: {str(e)}")
            
    def cleanup_transfer(self, client_id: str):
        """Clean up completed transfer."""
        with self.lock:
            if client_id in self.transfers:
                del self.transfers[client_id]
            if client_id in self.metadata:
                del self.metadata[client_id]