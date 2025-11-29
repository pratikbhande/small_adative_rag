"""Fixed Neural Bandit - CRITICAL FIXES for Terminal States & Q-Value Explosion"""

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from collections import deque
import random
from typing import List, Tuple, Dict, Optional
from pathlib import Path
from config import *


class DuelingDQN(nn.Module):
    """Dueling Deep Q-Network"""
    
    def __init__(self, input_dim: int, output_dim: int, hidden_dims: List[int]):
        super(DuelingDQN, self).__init__()
        
        layers = []
        prev_dim = input_dim
        for i, hidden_dim in enumerate(hidden_dims):
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.ReLU(),
                nn.Dropout(NEURAL_DROPOUT),
                nn.LayerNorm(hidden_dim)
            ])
            prev_dim = hidden_dim
        
        self.feature_extractor = nn.Sequential(*layers)
        
        self.value_stream = nn.Sequential(
            nn.Linear(prev_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 1)
        )
        
        self.advantage_stream = nn.Sequential(
            nn.Linear(prev_dim, 64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, output_dim)
        )
        
        self._initialize_weights()
    
    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
    
    def forward(self, x):
        features = self.feature_extractor(x)
        value = self.value_stream(features)
        advantages = self.advantage_stream(features)
        
        q_values = value + (advantages - advantages.mean(dim=1, keepdim=True))
        return q_values


class PrioritizedReplayBuffer:
    """Prioritized Experience Replay"""
    
    def __init__(self, capacity: int, alpha: float = 0.6):
        self.capacity = capacity
        self.alpha = alpha
        self.buffer = []
        self.priorities = []
        self.position = 0
    
    def add(self, experience: Tuple, priority: float = 1.0):
        max_priority = max(self.priorities) if self.priorities else 1.0
        
        if len(self.buffer) < self.capacity:
            self.buffer.append(experience)
            self.priorities.append(max_priority)
        else:
            self.buffer[self.position] = experience
            self.priorities[self.position] = max_priority
        
        self.position = (self.position + 1) % self.capacity
    
    def sample(self, batch_size: int, beta: float = 0.4):
        if len(self.buffer) == 0:
            return [], [], []
        
        priorities = np.array(self.priorities[:len(self.buffer)])
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        indices = np.random.choice(
            len(self.buffer),
            size=min(batch_size, len(self.buffer)),
            p=probabilities,
            replace=False
        )
        
        weights = (len(self.buffer) * probabilities[indices]) ** (-beta)
        weights /= weights.max()
        
        samples = [self.buffer[idx] for idx in indices]
        
        return samples, indices, weights
    
    def update_priorities(self, indices: List[int], priorities: List[float]):
        for idx, priority in zip(indices, priorities):
            self.priorities[idx] = priority + 1e-6
    
    def __len__(self):
        return len(self.buffer)


class NeuralBandit:
    """Fixed Neural Contextual Bandit with Stable Q-Learning"""
    
    def __init__(self, user_id: str, learning_rate: float = 0.0001):  # LOWERED LR
        self.user_id = user_id
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        
        self.policy_net = DuelingDQN(
            NEURAL_INPUT_DIM,
            NEURAL_OUTPUT_DIM,
            NEURAL_HIDDEN_DIMS
        ).to(self.device)
        
        self.target_net = DuelingDQN(
            NEURAL_INPUT_DIM,
            NEURAL_OUTPUT_DIM,
            NEURAL_HIDDEN_DIMS
        ).to(self.device)
        
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()
        
        # LOWERED learning rate for stability
        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=learning_rate,
            weight_decay=1e-5
        )
        self.loss_fn = nn.SmoothL1Loss()
        
        self.replay_buffer = PrioritizedReplayBuffer(TRAINING_BUFFER_SIZE)
        
        self.training_step = 0
        self.loss_history = deque(maxlen=100)
        self.q_value_history = deque(maxlen=100)
        self.reward_history = deque(maxlen=100)
        self.td_error_history = deque(maxlen=100)
        
        self.strategy_attempts = {s: 0 for s in STRATEGIES}
        
        self.beta = REPLAY_BETA_START
        self.beta_increment = (1.0 - REPLAY_BETA_START) / REPLAY_BETA_FRAMES
        
        self.model_path = MODELS_PATH / f"neural_bandit_{user_id}.pt"
        self.load_model()
    
    def predict(self, features: np.ndarray) -> np.ndarray:
        """Predict Q-values"""
        self.policy_net.eval()
        with torch.no_grad():
            features_tensor = torch.FloatTensor(features).unsqueeze(0).to(self.device)
            q_values = self.policy_net(features_tensor)
            
            # CLIP Q-values to prevent explosion
            q_values = torch.clamp(q_values, -10.0, 10.0)
            
            return q_values.cpu().numpy()[0]
    
    def add_experience(self, features: np.ndarray, action: int, reward: float, 
                      next_features: Optional[np.ndarray] = None):
        """Add experience"""
        current_q = self.predict(features)[action]
        priority = abs(reward - current_q) + 1e-5
        
        # Store whether this is a terminal state
        is_terminal = (next_features is None)
        
        experience = (features, action, reward, next_features, is_terminal)
        self.replay_buffer.add(experience, priority)
        
        self.reward_history.append(reward)
        self.strategy_attempts[STRATEGIES[action]] += 1
    
    def should_train(self) -> bool:
        return len(self.replay_buffer) >= MIN_BUFFER_FOR_TRAINING
    
    def train_batch(self, batch_size: int = BATCH_SIZE) -> Dict:
        """FIXED: Proper handling of terminal states"""
        if not self.should_train():
            return {
                'trained': False, 
                'reason': 'insufficient_data',
                'buffer_size': len(self.replay_buffer),
                'min_required': MIN_BUFFER_FOR_TRAINING
            }
        
        experiences, indices, weights = self.replay_buffer.sample(batch_size, self.beta)
        
        if not experiences:
            return {'trained': False, 'reason': 'sampling_failed'}
        
        # FIXED: Convert to numpy array first to avoid warning
        states = np.array([exp[0] for exp in experiences])
        actions = np.array([exp[1] for exp in experiences])
        rewards = np.array([exp[2] for exp in experiences])
        next_states = np.array([exp[3] if exp[3] is not None else exp[0] for exp in experiences])
        terminals = np.array([exp[4] for exp in experiences])  # Terminal flags
        
        # Convert to tensors
        states = torch.FloatTensor(states).to(self.device)
        actions = torch.LongTensor(actions).to(self.device)
        rewards = torch.FloatTensor(rewards).to(self.device)
        next_states = torch.FloatTensor(next_states).to(self.device)
        terminals = torch.BoolTensor(terminals).to(self.device)
        weights_tensor = torch.FloatTensor(weights).to(self.device)
        
        # Current Q values
        self.policy_net.train()
        current_q_values = self.policy_net(states)
        current_q = current_q_values.gather(1, actions.unsqueeze(1)).squeeze(1)
        
        # CRITICAL FIX: Proper terminal state handling
        with torch.no_grad():
            # For non-terminal states: use Double DQN
            next_actions = self.policy_net(next_states).argmax(dim=1)
            target_q_values = self.target_net(next_states)
            next_q = target_q_values.gather(1, next_actions.unsqueeze(1)).squeeze(1)
            
            # For terminal states: target is just reward (no future value)
            # For non-terminal: target is reward + gamma * next_q
            target = torch.where(
                terminals,
                rewards,  # Terminal: just reward
                rewards + NEURAL_GAMMA * next_q  # Non-terminal: reward + discounted future
            )
            
            # CLIP targets to prevent explosion
            target = torch.clamp(target, -10.0, 10.0)
        
        # TD error for priority updates
        td_errors = (target - current_q).abs()
        
        # Huber loss
        loss = (weights_tensor * nn.functional.smooth_l1_loss(
            current_q, 
            target, 
            reduction='none'
        )).mean()
        
        # Optimize with gradient clipping
        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), 1.0)
        self.optimizer.step()
        
        # Update priorities
        priorities = td_errors.detach().cpu().numpy() + 1e-6
        self.replay_buffer.update_priorities(indices, priorities.tolist())
        
        # Soft update target network (TAU-based)
        TAU = 0.005
        for target_param, param in zip(self.target_net.parameters(), self.policy_net.parameters()):
            target_param.data.copy_(TAU * param.data + (1.0 - TAU) * target_param.data)
        
        # Update training step
        self.training_step += 1
        
        # Anneal beta
        self.beta = min(1.0, self.beta + self.beta_increment)
        
        # Store metrics
        loss_value = loss.item()
        self.loss_history.append(loss_value)
        self.q_value_history.append(current_q.mean().item())
        self.td_error_history.append(td_errors.mean().item())
        
        return {
            'trained': True,
            'loss': loss_value,
            'avg_q_value': current_q.mean().item(),
            'avg_td_error': td_errors.mean().item(),
            'training_step': self.training_step,
            'buffer_size': len(self.replay_buffer),
            'beta': self.beta
        }
    
    def save_model(self):
        torch.save({
            'policy_net_state': self.policy_net.state_dict(),
            'target_net_state': self.target_net.state_dict(),
            'optimizer_state': self.optimizer.state_dict(),
            'training_step': self.training_step,
            'beta': self.beta,
            'strategy_attempts': self.strategy_attempts
        }, self.model_path)
    
    def load_model(self):
        if self.model_path.exists():
            try:
                checkpoint = torch.load(self.model_path, map_location=self.device)
                self.policy_net.load_state_dict(checkpoint['policy_net_state'])
                self.target_net.load_state_dict(checkpoint['target_net_state'])
                self.optimizer.load_state_dict(checkpoint['optimizer_state'])
                self.training_step = checkpoint.get('training_step', 0)
                self.beta = checkpoint.get('beta', REPLAY_BETA_START)
                self.strategy_attempts = checkpoint.get('strategy_attempts', {s: 0 for s in STRATEGIES})
                print(f"✅ Model loaded: step {self.training_step}")
            except Exception as e:
                print(f"⚠️ Failed to load model: {e}")
    
    def get_training_metrics(self) -> Dict:
        return {
            'training_steps': self.training_step,
            'buffer_size': len(self.replay_buffer),
            'recent_loss': np.mean(self.loss_history) if self.loss_history else 0.0,
            'recent_q_value': np.mean(self.q_value_history) if self.q_value_history else 0.0,
            'recent_reward': np.mean(self.reward_history) if self.reward_history else 0.0,
            'recent_td_error': np.mean(self.td_error_history) if self.td_error_history else 0.0,
            'loss_history': list(self.loss_history),
            'q_value_history': list(self.q_value_history),
            'reward_history': list(self.reward_history),
            'td_error_history': list(self.td_error_history),
            'beta': self.beta,
            'strategy_attempts': self.strategy_attempts,
            'training_ready': self.should_train()
        }
    
    def load_pretrained_weights(self, pretrained_user_id: str = "pretrained"):
        """Load pre-trained weights"""
        pretrained_path = MODELS_PATH / f"neural_bandit_{pretrained_user_id}.pt"
        
        if not pretrained_path.exists():
            print(f"⚠️  Pre-trained model not found: {pretrained_path}")
            return False
        
        try:
            checkpoint = torch.load(pretrained_path, map_location=self.device)
            
            self.policy_net.load_state_dict(checkpoint['policy_net_state'])
            self.target_net.load_state_dict(checkpoint['target_net_state'])
            
            print(f"✅ Loaded pre-trained weights from: {pretrained_user_id}")
            print(f"   Pre-trained training steps: {checkpoint.get('training_step', 0)}")
            print(f"   Your current step: {self.training_step}")
            
            return True
            
        except Exception as e:
            print(f"❌ Failed to load pre-trained weights: {e}")
            return False
    
    def needs_warm_start(self) -> bool:
        if not WARM_START_ENABLED:
            return False
        
        return any(
            count < WARM_START_MINIMUM_PER_STRATEGY 
            for count in self.strategy_attempts.values()
        )