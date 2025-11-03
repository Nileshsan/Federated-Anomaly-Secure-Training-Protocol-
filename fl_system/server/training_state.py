"""Training state management for federated learning server."""
import threading
import time
from dataclasses import dataclass
from typing import Dict, Set, Optional
import logging

logger = logging.getLogger('fl_server')

@dataclass
class ClientTrainingState:
    client_id: str
    current_round: int
    local_epochs_completed: int
    last_update_time: float
    model_size: Optional[int] = None
    chunks_received: int = 0
    total_chunks: Optional[int] = None
    training_complete: bool = False
    error_count: int = 0

class TrainingStateManager:
    def __init__(self):
        self.lock = threading.Lock()
        self.client_states: Dict[str, ClientTrainingState] = {}
        self.active_clients: Set[str] = set()
        self.current_round = 0
        self.training_active = False
        self._round_start_time = None
        
    def start_training(self):
        """Start a new training round."""
        with self.lock:
            self.training_active = True
            self.current_round += 1
            self._round_start_time = time.time()
            logger.info(f"Starting training round {self.current_round}")
            
    def register_client(self, client_id: str):
        """Register a new client for training."""
        with self.lock:
            if client_id not in self.client_states:
                self.client_states[client_id] = ClientTrainingState(
                    client_id=client_id,
                    current_round=self.current_round,
                    local_epochs_completed=0,
                    last_update_time=time.time()
                )
            self.active_clients.add(client_id)
            
    def update_client_progress(self, client_id: str, epochs_completed: int):
        """Update client training progress."""
        with self.lock:
            if client_id in self.client_states:
                state = self.client_states[client_id]
                state.local_epochs_completed = epochs_completed
                state.last_update_time = time.time()
                
    def start_model_transfer(self, client_id: str, total_chunks: int, model_size: int):
        """Track start of model transfer from client."""
        with self.lock:
            if client_id in self.client_states:
                state = self.client_states[client_id]
                state.chunks_received = 0
                state.total_chunks = total_chunks
                state.model_size = model_size
                
    def update_chunk_progress(self, client_id: str, chunks_received: int):
        """Update chunk transfer progress."""
        with self.lock:
            if client_id in self.client_states:
                state = self.client_states[client_id]
                state.chunks_received = chunks_received
                state.last_update_time = time.time()
                
    def complete_client_training(self, client_id: str):
        """Mark client training as complete for current round."""
        with self.lock:
            if client_id in self.client_states:
                state = self.client_states[client_id]
                state.training_complete = True
                logger.info(f"Client {client_id} completed training for round {self.current_round}")
                
    def check_round_completion(self) -> bool:
        """Check if current training round is complete."""
        with self.lock:
            if not self.active_clients:
                return False
            return all(
                state.training_complete 
                for state in self.client_states.values()
                if state.client_id in self.active_clients
            )
            
    def get_training_summary(self) -> dict:
        """Get summary of current training state."""
        with self.lock:
            return {
                'round': self.current_round,
                'active_clients': len(self.active_clients),
                'completed_clients': sum(
                    1 for state in self.client_states.values()
                    if state.training_complete
                ),
                'round_duration': time.time() - self._round_start_time if self._round_start_time else 0
            }