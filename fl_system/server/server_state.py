import threading
import logging
import socket
from typing import Optional

class ServerState:
    """Manages server state and thread control."""
    
    def __init__(self):
        self._running = False
        self._stop_event = threading.Event()
        self._state_lock = threading.Lock()
        self._socket: Optional[socket.socket] = None
        self.logger = logging.getLogger('fl_server')
        
    def start(self):
        """Start the server."""
        with self._state_lock:
            self._running = True
            self._stop_event.clear()
            
    def stop(self):
        """Stop the server."""
        with self._state_lock:
            self._running = False
            self._stop_event.set()
            
    @property
    def is_running(self):
        """Check if server is running."""
        with self._state_lock:
            return self._running
            
    def wait_for_stop(self, timeout=None):
        """Wait for server to stop."""
        return self._stop_event.wait(timeout)
        
    def set_socket(self, sock: socket.socket):
        """Set the server socket."""
        with self._state_lock:
            self._socket = sock
            
    def get_socket(self) -> Optional[socket.socket]:
        """Get the server socket."""
        with self._state_lock:
            return self._socket
            
    def close_socket(self):
        """Close the server socket safely."""
        with self._state_lock:
            if self._socket:
                try:
                    self._socket.close()
                except Exception as e:
                    self.logger.error(f"Error closing socket: {e}")
                finally:
                    self._socket = None