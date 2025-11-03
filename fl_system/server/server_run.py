def run_server(self):
    """Run the server in a separate thread."""
    if self.server_thread and self.server_thread.is_alive():
        self.logger.warning("Server already running")
        return
        
    self._stop_flag.clear()
    self.server_state.start()
    
    def server_loop():
        """Main server loop."""
        try:
            # Configure and bind socket
            self.configure_socket()
            self.server_socket.bind((self.SERVER_CONFIG['host'], self.SERVER_CONFIG['port']))
            self.server_socket.listen(self.SERVER_CONFIG['max_clients'])
            self.logger.info(f"Server started on {self.SERVER_CONFIG['host']}:{self.SERVER_CONFIG['port']}")
            
            while not self._stop_flag.is_set():
                try:
                    # Set a timeout so we can check stop flag
                    self.server_socket.settimeout(1.0)
                    try:
                        client_socket, address = self.server_socket.accept()
                        self.logger.info(f"New connection from {address}")
                        
                        # Handle client in thread pool
                        self.thread_pool.submit(self.handle_client_connection, client_socket, address)
                    except socket.timeout:
                        continue
                    except Exception as e:
                        if not self._stop_flag.is_set():
                            self.logger.error(f"Error accepting connection: {str(e)}")
                            
                time.sleep(0.1)  # Small delay to prevent tight loop
                
        except Exception as e:
            self.logger.error(f"Server error: {str(e)}")
        finally:
            self.cleanup()
            
    # Start server loop in thread
    self.server_thread = threading.Thread(target=server_loop, name="ServerThread")
    self.server_thread.daemon = False
    self.server_thread.start()
    
    self.logger.info("Server thread started")