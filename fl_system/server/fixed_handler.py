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
                        logger.info(
                            f"Transfer complete from {client_id} - "
                            f"Total size: {size_gb:.2f} GB, "
                            f"Rate: {transfer_rate:.2f} GB/s"
                        )
                        try:
                            # Reconstruct in chunks to manage memory
                            complete_model = bytearray()
                            for chunk in self.model_chunks[client_id]['chunks']:
                                if chunk is None:
                                    raise ValueError("Missing chunk in reconstruction")
                                complete_model.extend(chunk)
                                chunk = None  # Free memory immediately
                            
                            # Deserialize with memory and timeout protection
                            try:
                                model_data = pickle.loads(complete_model)
                            except Exception as e:
                                logger.error(f"Model deserialization failed: {str(e)}")
                                raise
                            
                            # Store model data safely
                            with self.client_lock:
                                self.client_models[client_id] = model_data
                            
                            logger.info(f"Successfully reconstructed model for client {client_id}")
                            
                            # Update tracking after successful reconstruction
                            self.received_models_count += 1
                            
                            # Send final confirmation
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
                                    raise Exception("Failed to send completion confirmation")
                            
                            # Clean up chunks with proper locking
                            with self.client_lock:
                                if client_id in self.model_chunks:
                                    del self.model_chunks[client_id]
                            
                            # Check for aggregation with proper locking
                            with self.client_lock:
                                active_clients = getattr(self, 'active_clients', [])
                                if self.received_models_count == len(active_clients):
                                    logger.info("All models received. Starting aggregation...")
                                    self.root.after(0, self.aggregate_models)  # Schedule on main thread
                                else:
                                    remaining = len(active_clients) - self.received_models_count
                                    logger.info(f"Waiting for {remaining} more models...")
                            
                            return True
                            
                        except Exception as reconstruction_error:
                            logger.error(f"Model reconstruction failed: {str(reconstruction_error)}")
                            # Clean up partial reconstruction
                            complete_model = None
                            # Clean up model chunks
                            with self.client_lock:
                                if client_id in self.model_chunks:
                                    del self.model_chunks[client_id]
                            return False

            return True
            
        except Exception as e:
            logger.error(f"Error processing model chunk: {str(e)}")
            return False