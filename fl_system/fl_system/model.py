import numpy as np
import tensorflow as tf
from tensorflow.keras import layers, models

class FederatedAutoencoder:
    def __init__(self, input_dim=None, seq_len=None, channels=1, latent_dim=32):
        """
        Initialize the Federated Autoencoder.
        
        Args:
            input_dim: Input dimension (number of features)
            seq_len: Sequence length (same as input_dim for 1D data)
            channels: Number of channels in input data
            latent_dim: Dimension of latent space
            
        Raises:
            ValueError: If dimensions are invalid or incompatible
        """
        # Handle input dimension
        if input_dim is not None:
            self.input_dim = input_dim
        elif seq_len is not None:
            self.input_dim = seq_len
        else:
            self.input_dim = 122  # default value
            
        self.seq_len = self.input_dim
        self.channels = channels
        self.latent_dim = latent_dim
        
        # Validate parameters
        if not isinstance(self.input_dim, (int, np.integer)) or self.input_dim <= 0:
            raise ValueError(f"Invalid input dimension: {self.input_dim}")
        if not isinstance(self.channels, (int, np.integer)) or self.channels <= 0:
            raise ValueError(f"Invalid number of channels: {self.channels}")
        if not isinstance(self.latent_dim, (int, np.integer)) or self.latent_dim <= 0:
            raise ValueError(f"Invalid latent dimension: {self.latent_dim}")
            
        try:
            self.model = self._build_model()
        except Exception as e:
            raise RuntimeError(f"Failed to build model: {str(e)}")
        
    def _build_model(self):
        inp = layers.Input(shape=(self.input_dim, self.channels))

        # Encoder
        x = layers.Conv1D(64, 3, padding='same', activation='relu')(inp)
        x = layers.MaxPooling1D(2, padding='same')(x)
        x = layers.Bidirectional(layers.LSTM(128, return_sequences=True))(x)
        x = layers.Bidirectional(layers.LSTM(64, return_sequences=False))(x)
        z = layers.Dense(self.latent_dim, activation='relu', name='latent')(x)
        
        # Decoder
        # Calculate proper dimensions for upsampling path
        compressed_dim = self.input_dim
        
        # Expand to full dimensionality
        x = layers.Dense(compressed_dim * 64, activation='relu')(z)
        x = layers.Reshape((compressed_dim, 64))(x)
        
        # Process sequence
        x = layers.Bidirectional(layers.LSTM(64, return_sequences=True))(x)
        x = layers.Conv1D(32, 3, padding='same', activation='relu')(x)
        
        # Final output layer - ensure output shape matches input
        out = layers.Conv1D(self.channels, 3, padding='same', activation='linear')(x)
        
        model = models.Model(inputs=inp, outputs=out)
        model.compile(optimizer='adam', loss='mse')
        return model
    
    def get_weights(self):
        """
        Get model weights as a list of numpy arrays.
        
        Returns:
            List of numpy arrays containing model weights
            
        Raises:
            RuntimeError: If model is not initialized
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")
        return self.model.get_weights()
    
    def set_weights(self, weights):
        """
        Set model weights from a list of numpy arrays.
        
        Args:
            weights: List of numpy arrays containing weights
            
        Raises:
            ValueError: If weights structure doesn't match model
            RuntimeError: If model is not initialized
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")
            
        try:
            self.model.set_weights(weights)
        except ValueError as e:
            raise ValueError(f"Invalid weights format: {str(e)}")
    
    def train_on_batch(self, x):
        """
        Train the model on a single batch of data.
        
        Args:
            x: Input data batch
            
        Returns:
            Training loss value
            
        Raises:
            ValueError: If input shape is invalid
            RuntimeError: If model is not initialized
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")
            
        if not isinstance(x, np.ndarray):
            x = np.array(x)
            
        if x.shape[1:] != (self.input_dim, self.channels):
            raise ValueError(f"Invalid input shape {x.shape}, expected (..., {self.input_dim}, {self.channels})")
            
        return self.model.train_on_batch(x, x)
    
    def predict(self, x):
        """
        Get model predictions.
        
        Args:
            x: Input data
            
        Returns:
            Model predictions
            
        Raises:
            ValueError: If input shape is invalid
            RuntimeError: If model is not initialized
        """
        if self.model is None:
            raise RuntimeError("Model not initialized")
            
        if not isinstance(x, np.ndarray):
            x = np.array(x)
            
        if x.shape[1:] != (self.input_dim, self.channels):
            raise ValueError(f"Invalid input shape {x.shape}, expected (..., {self.input_dim}, {self.channels})")
            
        return self.model.predict(x)

class FederatedAggregator:
    @staticmethod
    def aggregate_weights(weights_list):
        """
        Aggregate weights from multiple clients using FedAvg algorithm.
        
        Args:
            weights_list: List of weights from different clients
            
        Returns:
            Aggregated weights using FedAvg algorithm
            
        Raises:
            ValueError: If weights_list is empty or contains invalid weights
        """
        if not weights_list:
            raise ValueError("No weights provided for aggregation")
        
        try:
            # Validate weights structure
            first_weights = weights_list[0]
            for weights in weights_list[1:]:
                if len(weights) != len(first_weights):
                    raise ValueError("Inconsistent number of layers in weights")
                for w1, w2 in zip(weights, first_weights):
                    if w1.shape != w2.shape:
                        raise ValueError(f"Inconsistent weight shapes: {w1.shape} vs {w2.shape}")
            
            # Compute weighted average (FedAvg algorithm)
            avg_weights = []
            for weights_per_layer in zip(*weights_list):
                layer_weights = np.array(weights_per_layer)
                # Check for and handle NaN/Inf values
                if not np.all(np.isfinite(layer_weights)):
                    raise ValueError("Found NaN or Inf values in weights")
                avg_weights.append(np.mean(layer_weights, axis=0))
                
            return avg_weights
            
        except Exception as e:
            raise ValueError(f"Error during weight aggregation: {str(e)}")

def get_model_config(seq_len):
    """
    Return standard model configuration.
    
    Args:
        seq_len: Length of input sequences
        
    Returns:
        Dictionary containing model configuration
        
    Raises:
        ValueError: If seq_len is invalid
    """
    if not isinstance(seq_len, (int, np.integer)) or seq_len <= 0:
        raise ValueError(f"Invalid sequence length: {seq_len}. Must be a positive integer.")
        
    return {
        'seq_len': seq_len,
        'channels': 1,
        'latent_dim': 32
    }