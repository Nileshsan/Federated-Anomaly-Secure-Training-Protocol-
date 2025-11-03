def stop_server(self):
    """Stop the server gracefully."""
    try:
        self.logger.info("Stopping server...")
        self._stop_flag.set()
        self.server_state.stop()
        
        # Close server socket
        if self.server_socket:
            try:
                self.server_socket.close()
            except Exception as e:
                self.logger.error(f"Error closing server socket: {str(e)}")
        
        # Wait for server thread to finish
        if self.server_thread and self.server_thread.is_alive():
            self.server_thread.join(timeout=5.0)
            if self.server_thread.is_alive():
                self.logger.warning("Server thread did not stop gracefully")
        
        # Cleanup resources
        self.cleanup()
        self.logger.info("Server stopped successfully")
        
    except Exception as e:
        self.logger.error(f"Error stopping server: {str(e)}")
        raise

def cleanup(self):
    """Clean up server resources."""
    try:
        # Stop thread pool
        self.thread_pool.shutdown(wait=False)
        
        # Close all client connections
        for client_id, socket in list(self.client_sockets.items()):
            try:
                socket.close()
            except:
                pass
            
        # Clear data structures
        with self.client_lock:
            self.clients.clear()
            self.client_sockets.clear()
            self.client_protocols.clear()
            self.model_chunks.clear()
            
        self.logger.info("Cleanup completed")
        
    except Exception as e:
        self.logger.error(f"Error during cleanup: {str(e)}")