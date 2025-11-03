    def run_server(self):
        """Run the server in a separate thread."""
        if self.server_thread and self.server_thread.is_alive():
            self.logger.warning("Server already running")
            return
            
        # Clear stop flag and set running state
        self._stop_flag.clear()
        self.server_state.start()
        
        def server_loop():
            """Main server loop."""
            try:
                # Configure and bind socket
                self.configure_socket()
                self.server_socket.bind((self.SERVER_CONFIG['host'], self.SERVER_CONFIG['port']))
                self.server_socket.listen(self.SERVER_CONFIG['max_clients'])
                
                # Store socket in server state
                self.server_state.set_socket(self.server_socket)
                
                self.logger.info(f"Server started on {self.SERVER_CONFIG['host']}:{self.SERVER_CONFIG['port']}")
                
                while self.server_state.is_running and not self._stop_flag.is_set():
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
                                
                    except Exception as e:
                        if not self._stop_flag.is_set():
                            self.logger.error(f"Error in server loop: {str(e)}")
                        break
                        
                    time.sleep(0.1)  # Small delay to prevent tight loop
                    
            except Exception as e:
                self.logger.error(f"Server error: {str(e)}")
            finally:
                self.cleanup()
                
        # Start server loop in thread
        self.server_thread = threading.Thread(target=server_loop, name="ServerThread", daemon=False)
        self.server_thread.start()
        
        self.logger.info("Server thread started")

    def stop_server(self):
        """Stop the server gracefully."""
        try:
            self.logger.info("Stopping server...")
            self._stop_flag.set()
            self.server_state.stop()
            
            # Close server socket
            self.server_state.close_socket()
            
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
            # Close all client connections
            with self.client_lock:
                for client_id, socket in list(self.client_sockets.items()):
                    try:
                        socket.close()
                    except:
                        pass
                
                # Clear data structures
                self.clients.clear()
                self.client_sockets.clear()
                self.client_protocols.clear()
                self.model_chunks.clear()
            
            # Shutdown thread pool
            try:
                self.thread_pool.shutdown(wait=False)
            except:
                pass
                
            self.logger.info("Cleanup completed")
            
        except Exception as e:
            self.logger.error(f"Error during cleanup: {str(e)}")