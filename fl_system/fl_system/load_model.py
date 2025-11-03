import os
import json
import tensorflow as tf
from .model import FederatedAutoencoder

def load_latest_model(experiment_dir=None):
    """
    Load the latest saved model from experiments.
    
    Args:
        experiment_dir: Optional specific experiment directory to load from.
                      If None, loads from the most recent experiment.
    
    Returns:
        Loaded model instance
    """
    # Find latest experiment if not specified
    if experiment_dir is None:
        base_dir = "experiments"
        if not os.path.exists(base_dir):
            raise ValueError(f"Experiments directory {base_dir} not found")
            
        experiments = [d for d in os.listdir(base_dir) if d.startswith("experiment_")]
        if not experiments:
            raise ValueError("No experiments found")
            
        experiment_dir = os.path.join(base_dir, sorted(experiments)[-1])
    
    # Find models directory
    models_dir = os.path.join(experiment_dir, "models")
    if not os.path.exists(models_dir):
        raise ValueError(f"Models directory not found in {experiment_dir}")
    
    # Look for final model first
    model_path = os.path.join(models_dir, "final_model.keras")
    config_path = os.path.join(models_dir, "final_model_config.json")
    
    # If final model not found, get latest checkpoint
    if not os.path.exists(model_path):
        checkpoints = [f for f in os.listdir(models_dir) if f.startswith("model_round_") and f.endswith(".keras")]
        if not checkpoints:
            raise ValueError("No model checkpoints found")
            
        latest_checkpoint = sorted(checkpoints)[-1]
        model_path = os.path.join(models_dir, latest_checkpoint)
        config_path = os.path.join(models_dir, latest_checkpoint.replace(".keras", "_config.json"))
    
    # Load model configuration
    if os.path.exists(config_path):
        with open(config_path, 'r') as f:
            config = json.load(f)
    else:
        config = {'input_dim': 123, 'channels': 1, 'latent_dim': 32}  # Default values
    
    # Create model instance
    model = FederatedAutoencoder(
        input_dim=config['input_dim'],
        channels=config['channels'],
        latent_dim=config['latent_dim']
    )
    
    # Load weights
    model.model = tf.keras.models.load_model(model_path)
    
    return model, config

def get_available_models():
    """List all available trained models in experiments directory."""
    base_dir = "experiments"
    if not os.path.exists(base_dir):
        return []
        
    available_models = []
    for exp_dir in os.listdir(base_dir):
        if not exp_dir.startswith("experiment_"):
            continue
            
        models_dir = os.path.join(base_dir, exp_dir, "models")
        if not os.path.exists(models_dir):
            continue
            
        for model_file in os.listdir(models_dir):
            if model_file.endswith("_config.json"):
                config_path = os.path.join(models_dir, model_file)
                with open(config_path, 'r') as f:
                    config = json.load(f)
                    
                available_models.append({
                    'experiment': exp_dir,
                    'model_name': model_file.replace("_config.json", ""),
                    'config': config
                })
    
    return available_models