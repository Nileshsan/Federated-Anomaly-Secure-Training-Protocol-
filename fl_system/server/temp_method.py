    def _handle_model_chunk(self, message, client_socket):
        """Handle a model chunk message from a client."""
        try:
            start_time = time.time()
            client_id = message.get('client_id')
            if not client_id:
                raise ValueError("Missing client_id in message")

            # Extract chunk information
            payload = message.get('payload', {})
            if not payload:
                raise ValueError("Missing payload in chunk message")
            
            chunk_data = payload.get('chunk')
            chunk_index = payload.get('index')
            total_chunks = payload.get('total')
            chunk_checksum = payload.get('checksum')
            
            if any(v is None for v in [chunk_data, chunk_index, total_chunks]):
                raise ValueError("Missing required chunk information")
            
            # Initialize tracking if this is the first chunk
            if client_id not in self.model_chunks:
                self.model_chunks[client_id] = {
                    'chunks': [None] * total_chunks,
                    'total_chunks': total_chunks,
                    'received_chunks': 0,
                    'total_size': 0,
                    'start_time': time.time(),
                    'checksums': [None] * total_chunks
                }
            
            # Validate chunk index
            if not (0 <= chunk_index < total_chunks):
                raise ValueError(f"Invalid chunk index: {chunk_index}")
            
            # Process chunk if not already received
            if self.model_chunks[client_id]['chunks'][chunk_index] is None:
                # Verify checksum if provided
                if chunk_checksum:
                    import hashlib
                    received_checksum = hashlib.sha256(chunk_data).hexdigest()
                    if received_checksum != chunk_checksum:
                        raise ValueError(f"Checksum mismatch for chunk {chunk_index}")
                
                # Store chunk and update progress atomically
                with self.client_lock:
                    self.model_chunks[client_id]['chunks'][chunk_index] = chunk_data
                    self.model_chunks[client_id]['checksums'][chunk_index] = chunk_checksum
                    self.model_chunks[client_id]['received_chunks'] += 1
                    self.model_chunks[client_id]['total_size'] += len(chunk_data)
                    
                    # Calculate progress metrics
                    size_gb = self.model_chunks[client_id]['total_size'] / (1024**3)
                    progress = (self.model_chunks[client_id]['received_chunks'] / total_chunks) * 100
                    elapsed = time.time() - self.model_chunks[client_id]['start_time']
                    transfer_rate = size_gb / elapsed if elapsed > 0 else 0
                    
                    # Log progress
                    logger.info(
                        f"Received chunk {chunk_index + 1}/{total_chunks} "
                        f"({progress:.1f}%) - Total: {size_gb:.2f} GB from {client_id} "
                        f"@ {transfer_rate:.2f} GB/s"
                    )
                    
                    # Send acknowledgment
                    ack_message = {
                        'type': MessageType.MODEL_CHUNK_ACK.value,
                        'payload': {
                            'status': 'ok',
                            'chunk_index': chunk_index,
                            'total_received': self.model_chunks[client_id]['received_chunks'],
                            'total_chunks': total_chunks,
                            'total_size': size_gb,
                            'progress': progress,
                            'transfer_rate': transfer_rate,
                            'processing_time': time.time() - start_time
                        }
                    }
                    
                    # Send acknowledgment with proper error handling
                    with getattr(self, 'client_send_locks', {}).get(client_id, threading.Lock()):
                        if not self._send_with_retry(client_socket, ack_message):
                            raise ConnectionError("Failed to send chunk acknowledgment")
                    
                    # Check if transfer is complete
                    if self.model_chunks[client_id]['received_chunks'] == total_chunks:
                        logger.info(f"All chunks received from {client_id}, starting model reconstruction")
                        try:
                            # Reconstruct model from chunks
                            complete_model = bytearray()
                            for chunk in self.model_chunks[client_id]['chunks']:
                                if chunk is None:
                                    raise ValueError("Missing chunk in reconstruction")
                                complete_model.extend(chunk)
                                chunk = None  # Free memory
                            
                            # Deserialize model
                            model_data = pickle.loads(complete_model)
                            
                            # Store model and update state
                            self.client_models[client_id] = model_data
                            self.received_models_count += 1
                            
                            # Send completion message
                            complete_message = {
                                'type': MessageType.MODEL_UPDATE_PROCESSED.value,
                                'payload': {
                                    'status': 'success',
                                    'round': self.current_round,
                                    'process_time': time.time() - start_time
                                }
                            }
                            
                            # Send with proper locking and retry
                            with getattr(self, 'client_send_locks', {}).get(client_id, threading.Lock()):
                                if not self._send_with_retry(client_socket, complete_message):
                                    raise ConnectionError("Failed to send completion message")
                            
                            # Clean up chunks
                            with self.client_lock:
                                if client_id in self.model_chunks:
                                    del self.model_chunks[client_id]
                            
                            # Check for aggregation
                            with self.client_lock:
                                active_clients = getattr(self, 'active_clients', [])
                                if self.received_models_count == len(active_clients):
                                    logger.info("All models received. Starting aggregation...")
                                    self.root.after(0, self.aggregate_models)  # Schedule on main thread
                                else:
                                    remaining = len(active_clients) - self.received_models_count
                                    logger.info(f"Waiting for {remaining} more models...")
                            
                            return True
                            
                        except Exception as e:
                            logger.error(f"Error in model reconstruction: {str(e)}")
                            if client_id in self.model_chunks:
                                del self.model_chunks[client_id]
                            return False
            
            return True
            
        except Exception as e:
            logger.error(f"Error processing model chunk: {str(e)}")
            return False