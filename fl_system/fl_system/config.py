# Federated Learning System Configuration

# Model Configuration
MODEL_CONFIG = {
    'input_dim': 122,  # Number of features after preprocessing
    'channels': 1,
    'latent_dim': 32,
    'batch_size': 32,
    'epochs': 1  # Reduced to 1 epoch
}

# Network Configuration
NETWORK_CONFIG = {
    'server_host': 'localhost',
    'server_port': 5000,
    'max_clients': 5,
    'timeout': 30,  # seconds
    'heartbeat_interval': 5  # seconds
}

# Training Configuration
TRAINING_CONFIG = {
    'max_rounds': 10,
    'min_clients': 1,
    'update_threshold': 0.8,  # minimum similarity threshold for weight updates
    'convergence_threshold': 0.001,  # early stopping threshold
    'patience': 3  # number of rounds without improvement before early stopping
}

# Security Configuration
SECURITY_CONFIG = {
    'enable_encryption': True,
    'key_size': 2048,
    'signature_algorithm': 'sha256',
    'cert_validity_days': 365
}

# Data Preprocessing Configuration
PREPROCESSING_CONFIG = {
    'categorical_columns': ['protocol_type', 'service', 'flag'],
    'drop_columns': ['difficulty'],
    'label_column': 'label',
    'scaling_method': 'standard',  # 'standard' or 'minmax'
    'validation_split': 0.2
}

# System Configuration
SYSTEM_CONFIG = {
    'log_level': 'INFO',
    'log_format': '%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    'enable_tensorboard': True,
    'save_model_interval': 5  # save model every N rounds
}