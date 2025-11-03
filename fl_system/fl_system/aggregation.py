import numpy as np
from typing import List, Dict, Tuple, Optional, Union, Any
import tensorflow as tf
from scipy import stats
import logging
from datetime import datetime
import os

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class FederatedAggregator:
    """Advanced Federated Learning Aggregator with robust aggregation strategies and Byzantine fault tolerance.
    
    This class implements state-of-the-art federated learning aggregation methods including:
    - Multi-factor weight quality assessment
    - Byzantine fault detection and mitigation
    - Adaptive aggregation strategies
    - Statistical validation and outlier detection
    - Contribution-based weighting
    """
    
    VALID_METHODS = ['robust', 'median', 'trimmed', 'weighted']
    
    def __init__(self, 
                 default_method: str = 'robust',
                 trim_ratio: float = 0.1,
                 min_clients: int = 1,
                 byzantine_threshold: float = 2.0,
                 save_logs: bool = True):
        """Initialize the FederatedAggregator with configurable parameters.
        
        Args:
            default_method: Default aggregation method ('robust', 'median', 'trimmed', 'weighted')
            trim_ratio: Ratio of updates to trim (for robust and trimmed methods)
            min_clients: Minimum number of clients required for aggregation
            byzantine_threshold: Threshold for Byzantine detection (in std deviations)
            save_logs: Whether to save detailed logs of the aggregation process
        """
        if default_method not in self.VALID_METHODS:
            raise ValueError(f"Invalid aggregation method. Must be one of {self.VALID_METHODS}")
            
        self.default_method = default_method
        self.trim_ratio = trim_ratio
        self.min_clients = min_clients
        self.byzantine_threshold = byzantine_threshold
        self.save_logs = save_logs
        
        # Initialize logging directory
        if save_logs:
            self.log_dir = os.path.join("logs", "aggregation", 
                                      datetime.now().strftime("%Y%m%d_%H%M%S"))
            os.makedirs(self.log_dir, exist_ok=True)
    
    def compute_weight_quality(self, 
                          weights: List[np.ndarray], 
                          metrics: Dict[str, Any],
                          round_number: Optional[int] = None) -> Tuple[float, Dict[str, float]]:
        """
        Compute comprehensive quality score for client weights based on multiple factors.
        
        Args:
            weights: List of weight arrays from a client
            metrics: Dictionary containing training metrics (loss, accuracy, data_size, etc.)
            round_number: Optional training round number for temporal analysis
            
        Returns:
            Tuple of (final_quality_score, detailed_scores_dict)
        """
        try:
            detailed_scores = {}
            
            # 1. Validation metrics contribution
            loss = metrics.get('loss', float('inf'))
            accuracy = metrics.get('accuracy', 0.0)
            
            validation_score = 1.0 / (1.0 + loss)
            if accuracy > 0:
                validation_score *= accuracy
            detailed_scores['validation'] = validation_score
            
            # 2. Weight statistics contribution
            weight_norms = [np.linalg.norm(w) for w in weights]
            weight_means = [np.mean(np.abs(w)) for w in weights]
            weight_vars = [np.var(w) for w in weights]
            
            # Penalize extremely large/small weights and high variance
            norm_scores = [1.0 / (1.0 + np.abs(np.log10(max(norm, 1e-10)))) for norm in weight_norms]
            mean_scores = [1.0 / (1.0 + np.abs(np.log10(max(mean, 1e-10)))) for mean in weight_means]
            var_scores = [1.0 / (1.0 + var) for var in weight_vars]
            
            detailed_scores['weight_norms'] = np.mean(norm_scores)
            detailed_scores['weight_means'] = np.mean(mean_scores)
            detailed_scores['weight_variance'] = np.mean(var_scores)
            
            # 3. Data quality contribution
            data_size = metrics.get('data_size', 0)
            data_score = np.log1p(data_size) / 10.0
            detailed_scores['data_quality'] = data_score
            
            # 4. Gradient health checks
            has_nan = any(np.any(np.isnan(w)) for w in weights)
            has_inf = any(np.any(np.isinf(w)) for w in weights)
            if has_nan or has_inf:
                logger.warning("Found NaN or Inf values in weights")
                return 0.0, detailed_scores
            
            # 5. Weight staleness penalty (if round number provided)
            staleness_score = 1.0
            if round_number is not None and 'last_update_round' in metrics:
                staleness = round_number - metrics['last_update_round']
                staleness_score = np.exp(-max(0, staleness) / 5.0)  # Decay factor of 5 rounds
            detailed_scores['staleness'] = staleness_score
            
            # Combine scores with weighted importance
            final_score = (
                0.35 * validation_score +      # Highest weight to validation metrics
                0.20 * np.mean(norm_scores) +  # Weight statistics importance
                0.15 * np.mean(mean_scores) + 
                0.15 * np.mean(var_scores) +
                0.10 * data_score +           # Data quality contribution
                0.05 * staleness_score        # Small penalty for stale updates
            )
            
            final_score = np.clip(final_score, 0.0, 1.0)
            detailed_scores['final_score'] = final_score
            
            # Log detailed scores if enabled
            if self.save_logs:
                self._log_quality_scores(detailed_scores, metrics)
            
            return final_score, detailed_scores
            
        except Exception as e:
            logger.error(f"Error computing weight quality: {str(e)}")
            return 0.0, {'error': str(e)}
        
    def compute_pairwise_similarities(self, 
                                   weights_list: List[List[np.ndarray]],
                                   method: str = 'cosine') -> Tuple[np.ndarray, Dict[str, Any]]:
        """
        Compute pairwise similarities between client weights using multiple metrics.
        
        Args:
            weights_list: List of weight arrays from all clients
            method: Similarity metric to use ('cosine', 'euclidean', or 'combined')
            
        Returns:
            Tuple of (similarities_matrix, similarity_stats)
        """
        try:
            n_clients = len(weights_list)
            if n_clients < self.min_clients:
                raise ValueError(f"Need at least {self.min_clients} clients for similarity computation")
                
            similarities = np.zeros((n_clients, n_clients))
            similarity_stats = {
                'method': method,
                'min_similarity': float('inf'),
                'max_similarity': float('-inf'),
                'outliers': []
            }
            
            for i in range(n_clients):
                for j in range(i, n_clients):
                    w1_flat = np.concatenate([w.flatten() for w in weights_list[i]])
                    w2_flat = np.concatenate([w.flatten() for w in weights_list[j]])
                    
                    if method == 'cosine':
                        # Cosine similarity
                        sim = np.dot(w1_flat, w2_flat) / (np.linalg.norm(w1_flat) * np.linalg.norm(w2_flat))
                    elif method == 'euclidean':
                        # Normalized euclidean similarity
                        dist = np.linalg.norm(w1_flat - w2_flat)
                        sim = 1.0 / (1.0 + dist)
                    else:  # combined
                        # Combine both metrics
                        cos_sim = np.dot(w1_flat, w2_flat) / (np.linalg.norm(w1_flat) * np.linalg.norm(w2_flat))
                        euc_dist = np.linalg.norm(w1_flat - w2_flat)
                        euc_sim = 1.0 / (1.0 + euc_dist)
                        sim = 0.7 * cos_sim + 0.3 * euc_sim
                    
                    similarities[i, j] = similarities[j, i] = sim
                    
                    # Update similarity statistics
                    similarity_stats['min_similarity'] = min(similarity_stats['min_similarity'], sim)
                    similarity_stats['max_similarity'] = max(similarity_stats['max_similarity'], sim)
            
            # Compute additional statistics
            similarity_stats['mean_similarity'] = np.mean(similarities)
            similarity_stats['std_similarity'] = np.std(similarities)
            
            # Detect potential outliers
            mean_sims = np.mean(similarities, axis=1)
            outlier_threshold = np.mean(mean_sims) - self.byzantine_threshold * np.std(mean_sims)
            outlier_indices = np.where(mean_sims < outlier_threshold)[0]
            similarity_stats['outliers'] = outlier_indices.tolist()
            
            if self.save_logs:
                self._log_similarity_stats(similarity_stats)
            
            return similarities, similarity_stats
            
        except Exception as e:
            logger.error(f"Error computing similarities: {str(e)}")
            return np.zeros((n_clients, n_clients)), {'error': str(e)}
        
    def detect_byzantine_updates(self, 
                            weights_list: List[List[np.ndarray]], 
                            metrics_list: Optional[List[Dict[str, Any]]] = None,
                            similarities: Optional[Tuple[np.ndarray, Dict[str, Any]]] = None
                            ) -> Tuple[List[bool], Dict[str, Any]]:
        """
        Detect potentially malicious or byzantine updates using multiple detection methods.
        
        Args:
            weights_list: List of weight arrays from all clients
            metrics_list: Optional list of training metrics from clients
            similarities: Optional pre-computed similarities matrix and stats
            
        Returns:
            Tuple of (byzantine_flags, detection_stats)
        """
        try:
            n_clients = len(weights_list)
            if n_clients < self.min_clients:
                return [False] * n_clients, {'warning': 'Not enough clients for Byzantine detection'}
                
            detection_stats = {
                'n_clients': n_clients,
                'detection_methods': [],
                'byzantine_count': 0,
                'detection_confidence': {}
            }
            
            # 1. Similarity-based detection
            if not similarities:
                similarities, sim_stats = self.compute_pairwise_similarities(weights_list)
            else:
                similarities, sim_stats = similarities
                
            median_sims = np.median(similarities, axis=1)
            similarity_scores = (median_sims - np.min(median_sims)) / (np.max(median_sims) - np.min(median_sims))
            
            # 2. Quality-based detection
            if metrics_list:
                quality_scores = []
                for weights, metrics in zip(weights_list, metrics_list):
                    score, _ = self.compute_weight_quality(weights, metrics)
                    quality_scores.append(score)
                quality_scores = np.array(quality_scores)
            else:
                quality_scores = np.ones(n_clients)
                
            # 3. Statistical anomaly detection
            weight_stats = []
            for weights in weights_list:
                client_stats = {
                    'mean': np.mean([np.mean(w) for w in weights]),
                    'std': np.mean([np.std(w) for w in weights]),
                    'norm': np.mean([np.linalg.norm(w) for w in weights])
                }
                weight_stats.append(client_stats)
                
            # Combine detection methods
            is_byzantine = np.zeros(n_clients, dtype=bool)
            confidence_scores = np.zeros(n_clients)
            
            for i in range(n_clients):
                # Similarity check
                sim_confidence = 1.0 - similarity_scores[i]
                
                # Quality check
                qual_confidence = 1.0 - quality_scores[i]
                
                # Statistical check
                stats = weight_stats[i]
                stats_confidence = 0.0
                if stats['norm'] > np.median([s['norm'] for s in weight_stats]) * 2:
                    stats_confidence += 0.5
                if stats['std'] > np.median([s['std'] for s in weight_stats]) * 2:
                    stats_confidence += 0.5
                    
                # Combined confidence score
                confidence = 0.4 * sim_confidence + 0.4 * qual_confidence + 0.2 * stats_confidence
                confidence_scores[i] = confidence
                
                # Mark as byzantine if confidence exceeds threshold
                is_byzantine[i] = confidence > 0.7
                
            detection_stats.update({
                'byzantine_count': np.sum(is_byzantine),
                'detection_confidence': {i: confidence_scores[i] for i in range(n_clients)},
                'similarity_stats': sim_stats,
                'weight_stats': weight_stats
            })
            
            if self.save_logs:
                self._log_byzantine_detection(detection_stats)
            
            return list(is_byzantine), detection_stats
            
        except Exception as e:
            logger.error(f"Error in Byzantine detection: {str(e)}")
            return [False] * n_clients, {'error': str(e)}
        
    def aggregate_weights(self,
                      weights_list: List[List[np.ndarray]], 
                      metrics_list: Optional[List[Dict[str, Any]]] = None,
                      method: Optional[str] = None,
                      round_number: Optional[int] = None
                      ) -> Tuple[List[np.ndarray], Dict[str, Any]]:
        """
        Aggregate weights using specified method with comprehensive Byzantine fault tolerance.
        
        Args:
            weights_list: List of weight arrays from all clients
            metrics_list: Optional list of training metrics from clients
            method: Aggregation method ('robust', 'weighted', 'median', or 'trimmed')
            round_number: Optional training round number for temporal analysis
            
        Returns:
            Tuple of (aggregated_weights, aggregation_stats)
        """
        try:
            if not weights_list:
                raise ValueError("No weights to aggregate")
                
            method = method or self.default_method
            if method not in self.VALID_METHODS:
                raise ValueError(f"Invalid aggregation method. Must be one of {self.VALID_METHODS}")
                
            aggregation_stats = {
                'method': method,
                'n_clients_initial': len(weights_list),
                'round_number': round_number,
                'timestamps': {
                    'start': datetime.now().isoformat()
                }
            }
            
            n_clients = len(weights_list)
            if n_clients < self.min_clients:
                raise ValueError(f"Need at least {self.min_clients} clients for aggregation")
                
            if metrics_list is None:
                metrics_list = [{'loss': 0.0, 'data_size': 1.0}] * n_clients
                
            # 1. Byzantine Detection
            byzantine_flags, detection_stats = self.detect_byzantine_updates(weights_list, metrics_list)
            valid_indices = [i for i, is_byz in enumerate(byzantine_flags) if not is_byz]
            
            if not valid_indices:
                raise ValueError("No valid updates after Byzantine detection")
                
            weights_list = [weights_list[i] for i in valid_indices]
            metrics_list = [metrics_list[i] for i in valid_indices]
            
            aggregation_stats['byzantine_detection'] = detection_stats
            
            # 2. Quality Assessment
            quality_scores = []
            quality_details = []
            for weights, metrics in zip(weights_list, metrics_list):
                score, details = self.compute_weight_quality(weights, metrics, round_number)
                quality_scores.append(score)
                quality_details.append(details)
            
            aggregation_stats['quality_assessment'] = {
                'scores': quality_scores,
                'details': quality_details
            }
            
            # 3. Weight Aggregation
            aggregated_weights = []
            layer_stats = []
            
            for layer_idx in range(len(weights_list[0])):
                layer_updates = [w[layer_idx] for w in weights_list]
                layer_stat = {
                    'layer_index': layer_idx,
                    'update_stats': {
                        'mean': np.mean([np.mean(w) for w in layer_updates]),
                        'std': np.mean([np.std(w) for w in layer_updates]),
                        'max_abs': np.max([np.max(np.abs(w)) for w in layer_updates])
                    }
                }
                
                if method == 'robust':
                    # Enhanced robust aggregation with adaptive trimming
                    weights = np.array(quality_scores)
                    weights = weights / np.sum(weights)
                    
                    # Sort updates by quality score
                    sorted_idx = np.argsort(quality_scores)
                    sorted_updates = [layer_updates[i] for i in sorted_idx]
                    sorted_weights = weights[sorted_idx]
                    
                    # Adaptive trimming based on quality distribution
                    trim_ratio = min(self.trim_ratio, 
                                   0.5 * (1 - np.mean(quality_scores)))
                    n_trim = max(1, int(trim_ratio * len(sorted_updates)))
                    
                    used_updates = sorted_updates[n_trim:-n_trim]
                    used_weights = sorted_weights[n_trim:-n_trim]
                    used_weights = used_weights / np.sum(used_weights)
                    
                    avg_update = np.average(used_updates, weights=used_weights, axis=0)
                    layer_stat['method_details'] = {
                        'trim_ratio': trim_ratio,
                        'n_trimmed': n_trim * 2
                    }
                    
                elif method == 'median':
                    # Coordinate-wise median with consistency check
                    med_update = np.median(layer_updates, axis=0)
                    mad = np.median(np.abs(layer_updates - med_update), axis=0)
                    
                    # Filter out updates too far from median
                    valid_updates = [u for u in layer_updates 
                                   if np.mean(np.abs(u - med_update) <= 3 * mad)]
                    
                    if valid_updates:
                        avg_update = np.mean(valid_updates, axis=0)
                    else:
                        avg_update = med_update
                        
                    layer_stat['method_details'] = {
                        'mad': float(np.mean(mad)),
                        'n_valid': len(valid_updates)
                    }
                    
                elif method == 'trimmed':
                    # Enhanced trimmed mean with adaptive bounds
                    trim_ratio = min(self.trim_ratio,
                                   0.5 * (1 - np.mean(quality_scores)))
                    avg_update = stats.trim_mean(layer_updates, trim_ratio, axis=0)
                    layer_stat['method_details'] = {
                        'trim_ratio': trim_ratio
                    }
                    
                else:  # weighted
                    # Quality-weighted average with consistency check
                    weights = np.array(quality_scores)
                    weights = weights / np.sum(weights)
                    
                    # Check consistency of updates
                    mean_update = np.mean(layer_updates, axis=0)
                    distances = [np.mean((u - mean_update) ** 2) for u in layer_updates]
                    consistency_weights = 1.0 / (1.0 + np.array(distances))
                    
                    # Combine quality and consistency weights
                    final_weights = weights * consistency_weights
                    final_weights = final_weights / np.sum(final_weights)
                    
                    avg_update = np.average(layer_updates, weights=final_weights, axis=0)
                    layer_stat['method_details'] = {
                        'consistency_scores': list(consistency_weights)
                    }
                
                aggregated_weights.append(avg_update)
                layer_stats.append(layer_stat)
            
            aggregation_stats.update({
                'n_clients_final': len(valid_indices),
                'layer_stats': layer_stats,
                'timestamps': {
                    **aggregation_stats['timestamps'],
                    'end': datetime.now().isoformat()
                }
            })
            
            if self.save_logs:
                self._log_aggregation_stats(aggregation_stats)
            
            return aggregated_weights, aggregation_stats
            
        except Exception as e:
            logger.error(f"Error in weight aggregation: {str(e)}")
            raise
        """
        Aggregate weights using weighted average based on contribution size and quality.
        
        Args:
            weights_list: List of weight arrays from each client
            contributions: Number of training samples from each client
            quality_scores: Quality score for each client's update
            
        Returns:
            Aggregated weights
        """
        if not weights_list:
            raise ValueError("No weights to aggregate")
            
        # Detect anomalous updates
        anomalous = WeightAggregator.detect_anomalous_updates(weights_list)
        
        # Remove anomalous updates
        valid_weights = [w for w, is_anomalous in zip(weights_list, anomalous) if not is_anomalous]
        if contributions:
            valid_contributions = [c for c, is_anomalous in zip(contributions, anomalous) if not is_anomalous]
        if quality_scores:
            valid_scores = [s for s, is_anomalous in zip(quality_scores, anomalous) if not is_anomalous]
            
        if not valid_weights:
            raise ValueError("No valid updates after anomaly detection")
            
        # Compute weights for averaging
        if contributions and quality_scores:
            # Weight by both contribution size and quality
            weights = np.array(valid_contributions) * np.array(valid_scores)
        elif contributions:
            # Weight by contribution size only
            weights = np.array(valid_contributions)
        elif quality_scores:
            # Weight by quality only
            weights = np.array(valid_scores)
        else:
            # Simple average
            weights = np.ones(len(valid_weights))
            
        # Normalize weights
        weights = weights / weights.sum()
        
        # Compute weighted average
        avg_weights = []
        for layer_weights in zip(*valid_weights):
            avg_layer = np.zeros_like(layer_weights[0])
            for w, client_weights in zip(weights, layer_weights):
                avg_layer += w * client_weights
            avg_weights.append(avg_layer)
            
    def _log_quality_scores(self, scores: Dict[str, float], metrics: Dict[str, Any]) -> None:
        """Log detailed quality scores to file."""
        if not self.save_logs:
            return
            
        log_path = os.path.join(self.log_dir, 'quality_scores.jsonl')
        with open(log_path, 'a') as f:
            log_entry = {
                'timestamp': datetime.now().isoformat(),
                'scores': scores,
                'metrics': metrics
            }
            f.write(json.dumps(log_entry) + '\n')
            
    def _log_similarity_stats(self, stats: Dict[str, Any]) -> None:
        """Log similarity statistics to file."""
        if not self.save_logs:
            return
            
        log_path = os.path.join(self.log_dir, 'similarity_stats.jsonl')
        with open(log_path, 'a') as f:
            log_entry = {
                'timestamp': datetime.now().isoformat(),
                'stats': stats
            }
            f.write(json.dumps(log_entry) + '\n')
            
    def _log_byzantine_detection(self, stats: Dict[str, Any]) -> None:
        """Log Byzantine detection statistics to file."""
        if not self.save_logs:
            return
            
        log_path = os.path.join(self.log_dir, 'byzantine_detection.jsonl')
        with open(log_path, 'a') as f:
            log_entry = {
                'timestamp': datetime.now().isoformat(),
                'stats': stats
            }
            f.write(json.dumps(log_entry) + '\n')
            
    def _log_aggregation_stats(self, stats: Dict[str, Any]) -> None:
        """Log aggregation statistics to file."""
        if not self.save_logs:
            return
            
        log_path = os.path.join(self.log_dir, 'aggregation_stats.jsonl')
        with open(log_path, 'a') as f:
            log_entry = {
                'timestamp': datetime.now().isoformat(),
                'stats': stats
            }
            f.write(json.dumps(log_entry) + '\n')