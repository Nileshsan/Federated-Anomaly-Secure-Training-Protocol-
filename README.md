# FAST: Federated Anomaly Secure Training Protocol

A distributed computing protocol for federated anomaly detection in 6G networks. FAST enables parallel model training across multiple nodes while preserving data privacy and ensuring secure model aggregation.

## System Architecture

### Core Components

1. **Federation Protocol**
   ```
   Client ←→ Secure Channel ←→ Aggregation Server
      ↑          ↑                    ↑
   Local Data  Encryption        Global Model
   ```

2. **Node Architecture**
   ```
   ┌─ Local Node ─────────────────┐
   │ ┌─────────┐    ┌──────────┐  │
   │ │  Data   │ → │  Model   │  │    
   │ └─────────┘    └──────────┘  │
   │        ↓           ↓         │
   │    Training →  Weights       │
   └──────────────┼──────────────┘
                  ↓
         Secure Aggregation

## Technical Implementation

### 1. Model Architecture
```python
# Core model structure per node
class AnomalyDetector:
    def __init__(self):
        self.encoder = Sequential([
            Conv1D(64, kernel_size=3),
            BiLSTM(128),
            Dense(32)  # latent space
        ])
        self.decoder = Sequential([
            BiLSTM(64),
            Dense(feature_dim)
        ])
```

### 2. Federation Protocol
```python
# Weight averaging algorithm
def federated_average(weights_list, node_samples):
    return sum(w * (n/total_n) for w, n in zip(weights_list, node_samples))

# Secure aggregation with noise
def secure_aggregate(local_weights, noise_factor=0.01):
    noised_weights = add_gaussian_noise(local_weights, noise_factor)
    return federated_average(noised_weights)
```

### 3. Distributed Training Flow
```mermaid
graph TD
    A[Local Data] --> B[Train Local Model]
    B --> C{Compute Updates}
    C --> D[Encrypt Weights]
    D --> E[Send to Server]
    E --> F[Aggregate Updates]
    F --> G[Update Global Model]
    G --> H[Distribute New Weights]
    H --> B
```

## Files
- `FAST.ipynb`: Main notebook with all code and experiments
- `KDDTrain+.txt`, `KDDTest+.txt`: Training and test data (KDD Cup 99 format)
- `cleaned_dataset.csv`, `cleaned_dataset.xls`: Preprocessed datasets
- `feature_names.pkl`, `label_encoder.pkl`: Feature and label encoders
- `lightgbm_model.pkl`, `lightgbm_model.txt`: LightGBM model artifacts
- `kdd_anomaly_model.pkl`: Trained anomaly detection model
- `Requirements.txt`: Python dependencies

## Protocol Specifications

### 1. Communication Protocol
```
SERVER <----> CLIENT
  |            |
  v            v
[PORT 8080]   [SECURE SOCKET]
  |            |
  v            v
[WEIGHTS]     [LOCAL TRAINING]
```

### 2. Security Measures
- Encrypted weight transfer
- Differential privacy noise injection
- Secure aggregation protocol
- Update validation and verification

### 3. Performance Optimization
- Parallel processing of local updates
- Compressed weight transfer
- Asynchronous model updates
- Smart batching for efficiency

## Implementation Guide

### Quick Start
```bash
# Start server
python server.py --port 8080 --num_clients 5

# Start client (run on each node)
python client.py --server localhost:8080 --data_path /local/data
```

### Required Dependencies
```
tensorflow>=2.10.0
flower>=1.0.0
numpy>=1.21.0
cryptography>=3.4.0
```

### Project Structure
```
├── server/
│   ├── server.py         # Federation coordinator
│   ├── aggregator.py     # Weight aggregation logic
│   └── security.py       # Encryption and validation
├── client/
│   ├── client.py         # Federation client
│   ├── model.py          # Local model architecture
│   └── trainer.py        # Local training loop
└── utils/
    ├── encryption.py     # Security utilities
    └── metrics.py        # Performance tracking
```

### Configuration
```yaml
# config.yaml
server:
  port: 8080
  min_clients: 3
  rounds: 100
  
client:
  batch_size: 32
  local_epochs: 5
  learning_rate: 0.001

security:
  noise_factor: 0.01
  encryption_key_size: 2048
```

## Development and Testing

### Running Tests
```bash
# Unit tests
python -m pytest tests/

# Integration tests
python tests/integration_test.py
```

### Performance Monitoring
```python
# Monitor federation metrics
python tools/monitor.py --port 8080
```

### Debug Tools
```bash
# Check client connectivity
python tools/check_clients.py

# Validate model convergence
python tools/validate_model.py
```
