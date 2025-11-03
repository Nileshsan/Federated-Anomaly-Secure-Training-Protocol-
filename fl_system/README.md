# Federated Learning System for Anomaly Detection

This system implements a federated learning approach for anomaly detection using an autoencoder model. It consists of a central aggregator server and multiple client applications that can train the model on local data.

## System Components

1. Central Aggregator (Server)
   - GUI interface for monitoring training progress
   - Aggregates model weights from multiple clients
   - Implements the FedAvg algorithm
   - Saves the final federated model

2. Client Application
   - GUI interface for local training
   - Connects to the central server
   - Loads and preprocesses local data
   - Performs local training and sends updates to server

## Setup Instructions

1. Install required packages:
   ```
   pip install -r requirements.txt
   ```

2. Start the central aggregator:
   ```
   python server/server_gui.py
   ```

3. Start client applications (can run multiple instances):
   ```
   python client/client_gui.py
   ```

## Usage Instructions

### Central Aggregator:
1. Launch the server application
2. Click "Start Server" to begin listening for clients
3. Monitor connected clients and training progress
4. The final model will be saved automatically after training completes

### Client:
1. Launch the client application
2. Click "Connect to Server" to establish connection
3. Use "Load Data" to select your local training data
4. Training will begin automatically once data is loaded
5. Monitor training progress in the log window

## File Structure

```
fl_system/
├── model.py              # Base model architecture and FL components
├── requirements.txt      # Project dependencies
├── server/
│   └── server_gui.py    # Central aggregator application
└── client/
    └── client_gui.py    # Client application for local training
```

## Notes

- The system uses TCP/IP for communication between clients and server
- Default server address is localhost:5000
- Training parameters can be modified in the respective files
- The model architecture is based on the original autoencoder design