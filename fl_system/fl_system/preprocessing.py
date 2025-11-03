import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from .config import PREPROCESSING_CONFIG
import logging

logger = logging.getLogger(__name__)

class DataPreprocessor:
    def __init__(self, config=None):
        self.config = config or PREPROCESSING_CONFIG
        self.scaler = None
        self._initialize_scaler()
        self.feature_dims = None
        
    def _initialize_scaler(self):
        """Initialize the feature scaler based on configuration."""
        if self.config['scaling_method'].lower() == 'standard':
            self.scaler = StandardScaler()
        elif self.config['scaling_method'].lower() == 'minmax':
            self.scaler = MinMaxScaler()
        else:
            raise ValueError(f"Unknown scaling method: {self.config['scaling_method']}")
            
    def fit_transform(self, data):
        """Preprocess the data and fit the scaler."""
        try:
            # Make a copy to avoid modifying the original data
            df = data.copy()
            
            # Remove specified columns
            for col in self.config['drop_columns']:
                if col in df.columns:
                    df = df.drop(columns=[col])
                    
            # Extract labels if present
            labels = None
            if self.config['label_column'] in df.columns:
                labels = df[self.config['label_column']].map(lambda x: 0 if x == 'normal' else 1)
                df = df.drop(columns=[self.config['label_column']])
                
            # Handle categorical columns
            df = pd.get_dummies(df, columns=self.config['categorical_columns'])
            
            # Scale features
            features_scaled = self.scaler.fit_transform(df)
            
            # Store feature dimensions
            self.feature_dims = features_scaled.shape[1]
            
            # Reshape for the model (samples, features, channels)
            features_reshaped = features_scaled.reshape(-1, self.feature_dims, 1)
            
            logger.info(f"Preprocessed data shape: {features_reshaped.shape}")
            
            if labels is not None:
                return features_reshaped, labels
            return features_reshaped
            
        except Exception as e:
            logger.error(f"Error in data preprocessing: {str(e)}")
            raise
            
    def transform(self, data):
        """Transform new data using fitted scaler."""
        try:
            if self.scaler is None or self.feature_dims is None:
                raise ValueError("Preprocessor not fitted. Call fit_transform first.")
                
            df = data.copy()
            
            # Remove specified columns
            for col in self.config['drop_columns']:
                if col in df.columns:
                    df = df.drop(columns=[col])
                    
            # Extract labels if present
            labels = None
            if self.config['label_column'] in df.columns:
                labels = df[self.config['label_column']].map(lambda x: 0 if x == 'normal' else 1)
                df = df.drop(columns=[self.config['label_column']])
                
            # Handle categorical columns
            df = pd.get_dummies(df, columns=self.config['categorical_columns'])
            
            # Ensure all columns from training are present
            missing_cols = set(self.scaler.feature_names_in_) - set(df.columns)
            for col in missing_cols:
                df[col] = 0
                
            # Ensure columns are in the same order as during training
            df = df.reindex(columns=self.scaler.feature_names_in_, fill_value=0)
            
            # Scale features
            features_scaled = self.scaler.transform(df)
            
            # Reshape for the model
            features_reshaped = features_scaled.reshape(-1, self.feature_dims, 1)
            
            if labels is not None:
                return features_reshaped, labels
            return features_reshaped
            
        except Exception as e:
            logger.error(f"Error in data transformation: {str(e)}")
            raise
            
    def get_feature_dim(self):
        """Return the number of features after preprocessing."""
        if self.feature_dims is None:
            raise ValueError("Preprocessor not fitted. Call fit_transform first.")
        return self.feature_dims
        
    def save_state(self, path):
        """Save preprocessor state."""
        import joblib
        state = {
            'scaler': self.scaler,
            'feature_dims': self.feature_dims,
            'config': self.config
        }
        joblib.dump(state, path)
        
    @classmethod
    def load_state(cls, path):
        """Load preprocessor state."""
        import joblib
        state = joblib.load(path)
        preprocessor = cls(config=state['config'])
        preprocessor.scaler = state['scaler']
        preprocessor.feature_dims = state['feature_dims']
        return preprocessor