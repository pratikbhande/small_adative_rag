"""Enhanced RL Agent with Metrics Integration - DEMO OPTIMIZED & FUTURE-PROOF"""

import json
import numpy as np
from typing import Dict, List, Tuple, Optional
from datetime import datetime
from sentence_transformers import SentenceTransformer
from neural_bandit import NeuralBandit
from learning_metrics import LearningMetricsTracker
from config import *
import time
from collections import deque
import pickle
import hashlib  # 🔧 NEW: For intent hashing


class ConceptDriftDetector:
    """Detect concept drift using statistical methods"""
    
    def __init__(self, window_size: int = 15, reference_size: int = 30, threshold: float = 2.5):
        self.window_size = window_size
        self.reference_size = reference_size
        self.threshold = threshold
        
        self.window = deque(maxlen=window_size)
        self.reference_window = deque(maxlen=reference_size)
    
    def add_observation(self, reward: float):
        """Add a new observation"""
        self.window.append(reward)
        
        # Update reference window when window is full
        if len(self.window) == self.window_size:
            self.reference_window.append(np.mean(self.window))
    
    def detect_drift(self) -> Tuple[bool, float]:
        """
        Detect if there's concept drift
        Returns: (drift_detected, z_score)
        """
        if len(self.reference_window) < 5 or len(self.window) < self.window_size:
            return False, 0.0
        
        # Calculate statistics
        reference_mean = np.mean(self.reference_window)
        reference_std = np.std(self.reference_window)
        
        current_mean = np.mean(self.window)
        
        # Avoid division by zero
        if reference_std < 1e-6:
            return False, 0.0
        
        # Calculate z-score
        z_score = abs(current_mean - reference_mean) / reference_std
        
        # Detect drift if z-score exceeds threshold
        drift_detected = z_score > self.threshold
        
        return drift_detected, z_score
    
    def reset(self):
        """Reset the detector"""
        self.window.clear()
        self.reference_window.clear()


class EnhancedRLAgent:
    """Enhanced RL Agent with comprehensive metrics tracking"""
    
    def __init__(self, user_id: str):
        self.user_id = user_id
        
        # Files
        self.feedback_file = RL_DATA_PATH / f"feedback_{user_id}.json"
        self.strategy_file = RL_DATA_PATH / f"strategy_{user_id}.json"
        self.metrics_file = RL_DATA_PATH / f"metrics_{user_id}.json"
        
        # Load data
        self.strategy_stats = self._load_strategy_stats()
        self.feedback_history = self._load_feedback_history()
        self.detailed_metrics = self._load_metrics()
        
        # Neural bandit
        self.neural_bandit = NeuralBandit(user_id)
        if len(self.feedback_history) == 0:
            pretrained_loaded = self.neural_bandit.load_pretrained_weights("pretrained")
            if pretrained_loaded:
                print("🎯 Starting with pre-trained neural network!")
        
        # Metrics tracker for demo
        self.metrics_tracker = LearningMetricsTracker(user_id)
        
        # Sentence transformer
        self.embedder = SentenceTransformer(SENTENCE_TRANSFORMER_MODEL)
        
        # Adaptive epsilon
        self.epsilon = EPSILON_START
        self.epsilon_decay = EPSILON_DECAY
        self.epsilon_min = EPSILON_MIN
        self.query_count = len(self.feedback_history)
        
        # Performance tracking
        self.strategy_timing = {s: [] for s in STRATEGIES}
        self.strategy_cluster_performance = {}
        
        # Interaction counter
        self.interaction_count = len(self.feedback_history)
        
        # Concept drift detector
        self.drift_detector = ConceptDriftDetector(
            window_size=DRIFT_WINDOW_SIZE,
            reference_size=DRIFT_REFERENCE_SIZE,
            threshold=DRIFT_THRESHOLD
        )
    
    def _load_strategy_stats(self) -> Dict:
        if self.strategy_file.exists():
            with open(self.strategy_file, 'r') as f:
                return json.load(f)
        return {s: {"wins": 0, "total": 0, "reward_sum": 0.0, "avg_time": 0.0} 
                for s in STRATEGIES}
    
    def _save_strategy_stats(self):
        with open(self.strategy_file, 'w') as f:
            json.dump(self.strategy_stats, f, indent=2)
    
    def _load_feedback_history(self) -> List[Dict]:
        if self.feedback_file.exists():
            with open(self.feedback_file, 'r') as f:
                return json.load(f)
        return []
    
    def _save_feedback_history(self):
        with open(self.feedback_file, 'w') as f:
            json.dump(self.feedback_history[-1000:], f, indent=2)
    
    def _load_metrics(self) -> Dict:
        if self.metrics_file.exists():
            with open(self.metrics_file, 'r') as f:
                return json.load(f)
        return {
            'comparisons': [],
            'learning_curve': [],
            'strategy_evolution': []
        }
    
    def _save_metrics(self):
        with open(self.metrics_file, 'w') as f:
            json.dump(self.detailed_metrics, f, indent=2)
    
    # 🔧 NEW: Intent hashing function - WORKS FOR ANY INTENT!
    def _hash_intent_to_vector(self, intent: str, size: int = INTENT_HASH_SIZE) -> np.ndarray:
        """
        Convert intent string to fixed-size vector using feature hashing.
        
        This works for ANY intent, even new ones not seen during training!
        
        Examples:
          "definition"   → [0.8, -0.6, 0.3, -0.9, 0.5, -0.2, 0.7, -0.4]
          "procedure"    → [-0.4, 0.9, -0.7, 0.2, -0.8, 0.6, -0.3, 0.5]
          "infographics" → [0.6, -0.3, 0.9, -0.5, 0.1, -0.8, 0.4, -0.7]
        
        Each intent gets a unique, deterministic representation.
        """
        # Create hash from intent string
        hash_bytes = hashlib.md5(intent.encode('utf-8')).digest()
        
        # Convert bytes to fixed-size vector
        hash_vector = np.zeros(size)
        for i in range(size):
            # Use hash bytes to create values in [-1, 1] range
            byte_val = hash_bytes[i % len(hash_bytes)]
            hash_vector[i] = (byte_val / 127.5) - 1.0  # Normalize to [-1, 1]
        
        return hash_vector.astype(np.float32)
    
    # 🔧 CHANGED: Robust feature extraction with intent hashing
    def extract_features(self, query: str, cluster_feature_embedding: List[float], cluster_name: str = "") -> np.ndarray:
        """
        Extract ROBUST 424-dimensional feature vector.
        
        FUTURE-PROOF: Works with ANY intent (even new ones!)
        Dimensions: 384 + 11 + 11 + 8 + 5 + 3 + 2 = 424
        """
        
        # 1. Query embedding (384)
        query_embedding = self.embedder.encode(query)
        
        # 2. Cluster features (11): intent(6) + depth(3) + scope(2)
        # This already contains intent info from the classifier
        cluster_features = np.array(cluster_feature_embedding)
        
        # 3. User history features (11)
        total_queries = len(self.feedback_history)
        recent_window = self.feedback_history[-50:] if len(self.feedback_history) >= 50 else self.feedback_history
        
        if recent_window:
            avg_feedback = np.mean([f['reward'] for f in recent_window])
            positive_rate = np.mean([1 if f['reward'] > 0 else 0 for f in recent_window])
            
            # Strategy usage distribution (5 strategies)
            strategy_usage = [0.0] * len(STRATEGIES)
            for feedback in recent_window:
                strategy_idx = STRATEGIES.index(feedback['strategy'])
                strategy_usage[strategy_idx] += 1
            if sum(strategy_usage) > 0:
                strategy_usage = [u / sum(strategy_usage) for u in strategy_usage]
            
            # Recent trend
            if len(recent_window) >= 10:
                recent_10 = recent_window[-10:]
                recent_10_reward = np.mean([f['reward'] for f in recent_10])
            else:
                recent_10_reward = avg_feedback
            
            # Volatility
            if len(recent_window) >= 5:
                rewards = [f['reward'] for f in recent_window]
                reward_std = np.std(rewards)
            else:
                reward_std = 0.0
        else:
            avg_feedback = 0.0
            positive_rate = 0.5
            strategy_usage = [0.2] * len(STRATEGIES)
            recent_10_reward = 0.0
            reward_std = 0.0
        
        experience = min(total_queries / 100.0, 1.0)
        
        user_features = np.array([
            experience,
            (avg_feedback + 1) / 2.0,
            positive_rate,
            *strategy_usage,  # 5 dimensions
            (recent_10_reward + 1) / 2.0,
            reward_std,
            len(recent_window) / 50.0
        ])
        
        # 🔧 NEW: 4. Intent hash encoding (8) - ROBUST TO NEW INTENTS!
        # Extract intent from cluster_name
        if cluster_name:
            # Parse: "procedure_comprehensive_specific" → "procedure"
            intent_from_cluster = cluster_name.split('_')[0]
            # Hash it to 8D vector (works for ANY intent!)
            intent_hash = self._hash_intent_to_vector(intent_from_cluster)
        else:
            # No cluster name: use neutral zeros
            intent_hash = np.zeros(INTENT_HASH_SIZE, dtype=np.float32)
        
        # 5. Strategy success rates (5)
        strategy_success_features = []
        for strategy in STRATEGIES:
            stats = self.strategy_stats[strategy]
            if stats['total'] >= 3:
                win_rate = stats['wins'] / stats['total']
                normalized_rate = (win_rate - 0.5) * 2
            else:
                normalized_rate = 0.0
            strategy_success_features.append(normalized_rate)
        
        strategy_features = np.array(strategy_success_features)
        
        # 6. Time features (3)
        now = datetime.now()
        time_features = np.array([
            now.hour / 24.0,
            1.0 if now.weekday() >= 5 else 0.0,
            len(recent_window) / 50.0
        ])
        
        # 7. Extra features (2)
        extra_features = np.array([
            min(self.interaction_count / 50.0, 1.0),
            self.epsilon
        ])
        
        # Concatenate: 384 + 11 + 11 + 8 + 5 + 3 + 2 = 424
        feature_vector = np.concatenate([
            query_embedding,         # 384
            cluster_features,        # 11 (already has intent info from classifier)
            user_features,           # 11
            intent_hash,             # 8  ← 🔧 ROBUST: works for ANY intent!
            strategy_features,       # 5
            time_features,           # 3
            extra_features           # 2
        ])
        
        assert len(feature_vector) == 424, f"Feature dimension mismatch: {len(feature_vector)}"
        
        return feature_vector.astype(np.float32)
    
    def select_strategy(self, query: str, cluster_feature_embedding: List[float], 
                       cluster_name: str, best_strategy_for_cluster: Optional[str] = None,
                       response_start_time: float = None) -> Tuple[str, int, Dict]:
        """Intelligent strategy selection with warm-start"""
        
        # Extract features - WITH CLUSTER NAME FOR INTENT HASHING
        features = self.extract_features(query, cluster_feature_embedding, cluster_name)
        
        # Get Q-values
        q_values = self.neural_bandit.predict(features)
        
        # Warm-start: ensure each strategy is tried
        if self.neural_bandit.needs_warm_start():
            min_attempts = min(self.neural_bandit.strategy_attempts.values())
            underexplored = [
                i for i, s in enumerate(STRATEGIES)
                if self.neural_bandit.strategy_attempts[s] == min_attempts
            ]
            
            if underexplored and np.random.random() < 0.7:
                strategy_idx = np.random.choice(underexplored)
                selected_strategy = STRATEGIES[strategy_idx]
                selection_method = 'warm_start_exploration'
            else:
                strategy_idx = np.argmax(q_values)
                selected_strategy = STRATEGIES[strategy_idx]
                selection_method = 'exploitation'
        
        # Regular selection with epsilon-greedy
        elif np.random.random() < self.epsilon:
            strategy_idx = np.random.choice(len(STRATEGIES))
            selected_strategy = STRATEGIES[strategy_idx]
            selection_method = 'exploration'
        else:
            # Exploitation: use neural network
            strategy_idx = np.argmax(q_values)
            selected_strategy = STRATEGIES[strategy_idx]
            selection_method = 'exploitation'
        
        top_k = STRATEGY_K_VALUES.get(selected_strategy, 4)
        
        # Calculate confidence
        confidence = self._calculate_confidence()
        
        # Get Q-value for selected strategy
        selected_q_value = float(q_values[strategy_idx])
        
        selection_info = {
            'method': selection_method,
            'q_values': {STRATEGIES[i]: float(q_values[i]) for i in range(len(STRATEGIES))},
            'selected_q_value': selected_q_value,
            'epsilon': float(self.epsilon),
            'confidence': float(confidence),
            'cluster_name': cluster_name,
            'best_strategy_for_cluster': best_strategy_for_cluster,
            'selected_strategy': selected_strategy,
            'warm_start_active': self.neural_bandit.needs_warm_start(),
            'strategy_attempts': self.neural_bandit.strategy_attempts.copy()
        }
        
        return selected_strategy, top_k, selection_info
    
    def _calculate_confidence(self) -> float:
        """Calculate selection confidence based on experience and performance"""
        if len(self.feedback_history) < 10:
            return 0.3
        
        recent = self.feedback_history[-20:]
        positive = sum(1 for f in recent if f['reward'] > 0)
        win_rate = positive / len(recent)
        
        experience_factor = min(len(self.feedback_history) / 100.0, 1.0)
        performance_factor = win_rate
        
        confidence = (experience_factor * 0.4 + performance_factor * 0.6)
        
        return min(max(confidence, 0.0), 1.0)
    
    def record_feedback(self, query: str, strategy: str, response: str, 
                       feedback: int, cluster_name: str, features: np.ndarray,
                       selection_info: Dict = None) -> Dict:
        """Record user feedback and trigger learning - WITH SMART DRIFT HANDLING"""
        
        reward = POSITIVE_REWARD if feedback > 0 else NEGATIVE_REWARD
        
        # Update interaction count
        self.interaction_count += 1
        
        # Store feedback
        feedback_entry = {
            'query': query,
            'strategy': strategy,
            'response': response,
            'feedback': feedback,
            'reward': reward,
            'cluster_name': cluster_name,
            'timestamp': datetime.now().isoformat(),
            'epsilon': self.epsilon
        }
        
        self.feedback_history.append(feedback_entry)
        
        # Update strategy stats
        self.strategy_stats[strategy]['total'] += 1
        if reward > 0:
            self.strategy_stats[strategy]['wins'] += 1
        self.strategy_stats[strategy]['reward_sum'] += reward
        
        # Drift detection
        self.drift_detector.add_observation(reward)
        drift_detected, z_score = self.drift_detector.detect_drift()
        
        if drift_detected:
            print(f"⚠️ CONCEPT DRIFT DETECTED! Z-score: {z_score:.2f}")
        
        # Get Q-value and TD error for metrics
        action_idx = STRATEGIES.index(strategy)
        q_values = self.neural_bandit.predict(features)
        selected_q = float(q_values[action_idx])
        
        # Calculate TD error
        td_error = reward - selected_q
        
        # Record in metrics tracker
        self.metrics_tracker.record_interaction(
            reward=reward,
            strategy=strategy,
            q_value=selected_q,
            td_error=td_error,
            epsilon=self.epsilon
        )
        
        # Add to neural network experience
        self.neural_bandit.add_experience(features, action_idx, reward)
        
        # Train if we have enough data
        training_result = None
        if self.neural_bandit.should_train():
            training_result = self.neural_bandit.train_batch()
            
            if training_result and training_result.get('trained'):
                print(f"🧠 NN Training: Loss={training_result['loss']:.4f}, Q={training_result['avg_q_value']:.3f}")
        
        # Smart epsilon management
        if drift_detected:
            old_epsilon = self.epsilon
            boost_amount = (EPSILON_START - self.epsilon) * 0.3
            self.epsilon = min(EPSILON_START, self.epsilon + boost_amount)
            print(f"🔄 DRIFT RECOVERY: ε {old_epsilon:.3f} → {self.epsilon:.3f} (Z={z_score:.2f})")
        else:
            self.epsilon = max(self.epsilon_min, self.epsilon * self.epsilon_decay)
        
        # Save state
        self._save_strategy_stats()
        self._save_feedback_history()
        self.neural_bandit.save_model()
        self.metrics_tracker.save_metrics()
        
        return {
            'reward': reward,
            'strategy': strategy,
            'drift_detected': drift_detected,
            'z_score': z_score if drift_detected else 0.0,
            'training_result': training_result,
            'new_epsilon': self.epsilon,
            'interaction_count': self.interaction_count,
            'epsilon_boosted': drift_detected
        }
    
    def set_adaptive_epsilon(self, num_queries: int):
        """Set epsilon parameters adaptively based on expected training length"""
        from config import get_adaptive_epsilon_params
        
        params = get_adaptive_epsilon_params(num_queries)
        
        self.epsilon = params['start']
        self.epsilon_decay = params['decay']
        self.epsilon_min = params['min']
        
        print(f"🎯 ADAPTIVE EPSILON CONFIGURED:")
        print(f"   Training queries: {num_queries}")
        print(f"   {params['description']}")
        print(f"   Start: {params['start']:.2f}")
        print(f"   Decay: {params['decay']:.2f}")
        print(f"   Min: {params['min']:.2f}")
        print(f"   Expected ε at query {num_queries}: {params['start'] * (params['decay'] ** num_queries):.2f}")
        print()
    
    def get_performance_metrics(self) -> Dict:
        """Comprehensive metrics including learning tracker"""
        total = len(self.feedback_history)
        positive = sum(1 for f in self.feedback_history if f['reward'] > 0)
        
        metrics = {
            'total_interactions': total,
            'positive_feedback': positive,
            'negative_feedback': total - positive,
            'success_rate': positive / total if total > 0 else 0.0,
            'current_epsilon': self.epsilon,
            'confidence': self._calculate_confidence(),
            'strategy_performance': {}
        }
        
        # Strategy performance
        for strategy in STRATEGIES:
            stats = self.strategy_stats[strategy]
            total_uses = stats['total']
            if total_uses > 0:
                win_rate = stats['wins'] / total_uses
                avg_reward = stats['reward_sum'] / total_uses
            else:
                win_rate = 0.0
                avg_reward = 0.0
            
            metrics['strategy_performance'][strategy] = {
                'total': total_uses,
                'wins': stats['wins'],
                'win_rate': round(win_rate, 3),
                'avg_reward': round(avg_reward, 3),
                'avg_time': round(stats.get('avg_time', 0.0), 3)
            }
        
        # Neural network metrics
        nn_metrics = self.neural_bandit.get_training_metrics()
        metrics['neural_network'] = nn_metrics
        
        # Learning health
        metrics['learning_health'] = self.metrics_tracker.get_learning_health_score()
        metrics['learning_indicators'] = self.metrics_tracker.get_learning_indicators()
        metrics['strategy_insights'] = self.metrics_tracker.get_strategy_insights()
        
        # Recent performance
        if total >= 20:
            recent = self.feedback_history[-20:]
            recent_positive = sum(1 for f in recent if f['reward'] > 0)
            metrics['recent_success_rate'] = recent_positive / 20
        else:
            metrics['recent_success_rate'] = metrics['success_rate']
        
        # Current performance for cards
        metrics['current_performance'] = self.metrics_tracker.current_performance
        
        return metrics
    
    def get_learning_history(self) -> Dict:
        """Learning history for visualization"""
        history = {
            'timestamps': [],
            'rewards': [],
            'strategies': [],
            'cluster_names': [],
            'cumulative_reward': [],
            'epsilons': [],
            'q_values': []
        }
        
        cumulative = 0
        for feedback in self.feedback_history[-200:]:
            history['timestamps'].append(feedback['timestamp'])
            history['rewards'].append(feedback['reward'])
            history['strategies'].append(feedback['strategy'])
            history['cluster_names'].append(feedback.get('cluster_name', 'unknown'))
            cumulative += feedback['reward']
            history['cumulative_reward'].append(cumulative)
            
            idx = len(history['rewards'])
            epsilon_at_time = max(EPSILON_MIN, EPSILON_START * (EPSILON_DECAY ** idx))
            history['epsilons'].append(epsilon_at_time)
        
        history['q_values'] = list(self.neural_bandit.q_value_history)
        
        return history
    
    def save_state(self, filepath: Path):
        """Save RL agent state for demo"""
        state = {
            'epsilon': self.epsilon,
            'strategy_stats': self.strategy_stats,
            'interaction_count': self.interaction_count,
            'drift_detector_state': {
                'window': list(self.drift_detector.window),
                'reference': list(self.drift_detector.reference_window)
            }
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
    
    def load_state(self, filepath: Path):
        """Load RL agent state from demo"""
        if not filepath.exists():
            return
        
        try:
            with open(filepath, 'rb') as f:
                state = pickle.load(f)
            
            self.epsilon = state['epsilon']
            self.strategy_stats = state['strategy_stats']
            self.interaction_count = state['interaction_count']
            
            drift_state = state['drift_detector_state']
            self.drift_detector.window = deque(drift_state['window'], maxlen=DRIFT_WINDOW_SIZE)
            self.drift_detector.reference_window = deque(drift_state['reference'], maxlen=DRIFT_REFERENCE_SIZE)
            
        except Exception as e:
            print(f"Error loading state: {e}")
    
    def get_decision_explanation(self, selection_info: Dict) -> Dict:
        """Generate human-readable explanation"""
        
        if not isinstance(selection_info, dict):
            return {
                'method': 'unknown',
                'strategy': 'unknown',
                'reason': '❓ Decision information unavailable',
                'confidence': 'low',
                'learning_applied': False,
                'details': {}
            }
        
        method = selection_info.get('method', 'unknown')
        strategy = selection_info.get('selected_strategy', 'unknown')
        
        explanation = {
            'method': method,
            'strategy': strategy,
            'reason': '',
            'confidence': 'medium',
            'learning_applied': True,
            'details': {}
        }
        
        if method == 'exploration':
            explanation['reason'] = f"🎲 **Exploring**: Trying '{strategy}' to learn more"
            explanation['confidence'] = 'low'
            explanation['learning_applied'] = False
            explanation['details'] = {
                'epsilon': selection_info.get('epsilon', 0),
                'message': 'Exploring different strategies'
            }
        
        elif method == 'exploitation':
            explanation['reason'] = f"🧠 **Neural Network**: AI predicted '{strategy}' is best"
            explanation['confidence'] = 'high'
            explanation['learning_applied'] = True
            q_values = selection_info.get('q_values', {})
            explanation['details'] = {
                'q_values': q_values,
                'message': 'Using learned patterns'
            }
        
        elif method == 'warm_start_exploration':
            explanation['reason'] = f"🔥 **Warm Start**: Trying '{strategy}' for balanced data"
            explanation['confidence'] = 'low'
            explanation['learning_applied'] = False
            explanation['details'] = {
                'message': 'Collecting initial samples'
            }
        
        else:
            explanation['reason'] = f"📊 **Default**: Selected '{strategy}'"
            explanation['confidence'] = 'low'
            explanation['learning_applied'] = False
        
        return explanation
    
    def get_epsilon_status(self) -> Dict:
        """Get detailed epsilon status for debugging"""
        return {
            'current': self.epsilon,
            'min': self.epsilon_min,
            'start': EPSILON_START,
            'decay_rate': self.epsilon_decay,
            'queries_processed': len(self.feedback_history),
            'drift_boost_multiplier': EPSILON_DRIFT_BOOST,
            'exploration_percentage': f"{self.epsilon * 100:.1f}%"
        }