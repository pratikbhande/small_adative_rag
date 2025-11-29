# learning_metrics.py
"""Comprehensive learning metrics and indicators"""

import numpy as np
from typing import Dict, List, Tuple
from collections import deque
import json
from pathlib import Path


class LearningMetricsTracker:
    """
    Track and analyze learning progress with clear indicators
    Provides evidence that NN and RL are actually helping
    """
    
    def __init__(self, user_id: str):
        self.user_id = user_id
        self.metrics_file = Path(f"./data/rl_data/learning_metrics_{user_id}.json")
        self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        
        # Real-time tracking
        self.session_rewards = deque(maxlen=1000)
        self.session_strategies = deque(maxlen=1000)
        self.session_q_values = deque(maxlen=1000)
        self.session_td_errors = deque(maxlen=1000)
        self.session_epsilons = deque(maxlen=1000)
        
        # Session statistics
        self.session_start_time = None
        self.total_interactions = 0
        self.positive_feedback_count = 0
        self.negative_feedback_count = 0
        
        # Learning indicators
        self.baseline_performance = 0.5  # Random strategy
        self.current_performance = 0.5
        self.best_performance = 0.5
        
        # Load historical data
        self.load_metrics()
    
    def record_interaction(self, reward: float, strategy: str, q_value: float, 
                          td_error: float = 0.0, epsilon: float = 0.0):
        """Record a single interaction"""
        self.session_rewards.append(reward)
        self.session_strategies.append(strategy)
        self.session_q_values.append(q_value)
        self.session_td_errors.append(abs(td_error))
        self.session_epsilons.append(epsilon)
        
        self.total_interactions += 1
        
        if reward > 0:
            self.positive_feedback_count += 1
        else:
            self.negative_feedback_count += 1
        
        # Update current performance (rolling window)
        if len(self.session_rewards) >= 10:
            recent = list(self.session_rewards)[-20:]
            self.current_performance = sum(1 for r in recent if r > 0) / len(recent)
            self.best_performance = max(self.best_performance, self.current_performance)
    
    def get_learning_health_score(self) -> Dict:
        """
        Calculate overall learning health (0-100)
        Returns: Dict with score, status, and details
        """
        
        if len(self.session_rewards) < 10:
            return {
                'health_score': 50.0,
                'health_status': "Collecting Data",
                'details': {
                    'reason': 'insufficient_data',
                    'interactions': len(self.session_rewards),
                    'success_rate': 0.5,
                    'improvement_over_baseline': 0.0,
                    'q_stability': 50.0,
                    'td_improvement': 0.0,
                    'current_epsilon': 0.0,
                    'component_scores': {
                        'success': 50.0,
                        'stability': 50.0,
                        'td_error': 50.0,
                        'balance': 50.0
                    }
                }
            }
        
        # 1. Success Rate Improvement (40% weight)
        success_rate = self.current_performance
        improvement_over_baseline = (success_rate - self.baseline_performance) / (self.baseline_performance + 1e-6)
        success_score = min(100, max(0, 50 + improvement_over_baseline * 100))
        
        # 2. Q-Value Stability (20% weight)
        if len(self.session_q_values) > 20:
            recent_q = list(self.session_q_values)[-20:]
            q_std = np.std(recent_q)
            q_mean = np.mean(recent_q)
            # Lower coefficient of variation = more stable
            q_stability = max(0, 100 - (q_std / (abs(q_mean) + 1e-6)) * 100)
        else:
            q_stability = 50
        
        # 3. TD Error Reduction (20% weight)
        td_improvement = 0.0
        if len(self.session_td_errors) > 20:
            early_td = np.mean(list(self.session_td_errors)[:10])
            recent_td = np.mean(list(self.session_td_errors)[-10:])
            td_improvement = max(0, (early_td - recent_td) / (early_td + 1e-6))
            td_score = 50 + td_improvement * 50
        else:
            td_score = 50
        
        # 4. Exploration-Exploitation Balance (20% weight)
        current_epsilon = 0.0
        if len(self.session_epsilons) > 0:
            current_epsilon = self.session_epsilons[-1]
            # Good balance: epsilon between 0.05 and 0.3
            if 0.05 <= current_epsilon <= 0.3:
                balance_score = 100
            elif current_epsilon < 0.05:
                balance_score = 70  # Maybe too greedy
            else:
                balance_score = 80  # Still exploring (good early on)
        else:
            balance_score = 50
        
        # Weighted average
        health_score = (
            success_score * 0.4 +
            q_stability * 0.2 +
            td_score * 0.2 +
            balance_score * 0.2
        )
        
        # Determine status
        if health_score >= 75:
            status = "Excellent"
        elif health_score >= 60:
            status = "Good"
        elif health_score >= 50:
            status = "Learning"
        else:
            status = "Exploring"
        
        details = {
            'success_rate': success_rate,
            'improvement_over_baseline': improvement_over_baseline,
            'q_stability': q_stability,
            'td_improvement': td_improvement,
            'current_epsilon': current_epsilon,
            'component_scores': {
                'success': success_score,
                'stability': q_stability,
                'td_error': td_score,
                'balance': balance_score
            }
        }
        
        return {
            'health_score': health_score,
            'health_status': status,
            'details': details
        }
    
    def get_strategy_insights(self) -> Dict:
        """Analyze which strategies are working best"""
        
        if not self.session_strategies:
            return {}
        
        strategy_stats = {}
        
        for i, strategy in enumerate(self.session_strategies):
            if strategy not in strategy_stats:
                strategy_stats[strategy] = {
                    'uses': 0,
                    'successes': 0,
                    'total_reward': 0.0,
                    'avg_q_value': []
                }
            
            strategy_stats[strategy]['uses'] += 1
            strategy_stats[strategy]['total_reward'] += self.session_rewards[i]
            
            if self.session_rewards[i] > 0:
                strategy_stats[strategy]['successes'] += 1
            
            if i < len(self.session_q_values):
                strategy_stats[strategy]['avg_q_value'].append(self.session_q_values[i])
        
        # Calculate final metrics
        for strategy in strategy_stats:
            stats = strategy_stats[strategy]
            stats['win_rate'] = stats['successes'] / stats['uses'] if stats['uses'] > 0 else 0
            stats['avg_reward'] = stats['total_reward'] / stats['uses'] if stats['uses'] > 0 else 0
            stats['avg_q'] = np.mean(stats['avg_q_value']) if stats['avg_q_value'] else 0
            del stats['avg_q_value']  # Remove raw data
        
        return strategy_stats
    
    def get_learning_indicators(self) -> Dict:
        """
        Get clear YES/NO indicators for demo
        """
        
        if len(self.session_rewards) < 20:
            return {
                'is_learning': '⏳ Collecting Data',
                'is_improving': '⏳ Collecting Data',
                'is_better_than_random': '⏳ Collecting Data',
                'confidence_level': 'Low (need more data)',
                'recommendation': 'Process more queries',
                'current_success_rate': f"{self.current_performance:.1%}",
                'baseline': "50%",
                'improvement': f"{(self.current_performance - 0.5) * 100:+.1f}%"
            }
        
        # 1. Is it learning? (TD error decreasing)
        if len(self.session_td_errors) >= 20:
            early_td = np.mean(list(self.session_td_errors)[:10])
            recent_td = np.mean(list(self.session_td_errors)[-10:])
            is_learning = '✅ YES' if recent_td < early_td * 0.9 else '🔄 SLOW'
        else:
            is_learning = '⏳ Too Early'
        
        # 2. Is it improving? (Success rate trending up)
        if len(self.session_rewards) >= 30:
            first_third = list(self.session_rewards)[:len(self.session_rewards)//3]
            last_third = list(self.session_rewards)[-len(self.session_rewards)//3:]
            
            early_success = sum(1 for r in first_third if r > 0) / len(first_third)
            recent_success = sum(1 for r in last_third if r > 0) / len(last_third)
            
            is_improving = '✅ YES' if recent_success > early_success * 1.1 else '➡️ STABLE'
        else:
            is_improving = '⏳ Too Early'
        
        # 3. Better than random?
        current_success = self.current_performance
        is_better = '✅ YES' if current_success > 0.55 else '❌ NO' if current_success < 0.45 else '➡️ SIMILAR'
        
        # 4. Confidence level
        if len(self.session_rewards) >= 50:
            confidence = 'High'
        elif len(self.session_rewards) >= 30:
            confidence = 'Medium'
        else:
            confidence = 'Low'
        
        # 5. Recommendation
        if current_success > 0.6:
            recommendation = '🎉 System performing well!'
        elif current_success > 0.5:
            recommendation = '📈 Keep going, improving!'
        else:
            recommendation = '🔄 Need more diverse training'
        
        return {
            'is_learning': is_learning,
            'is_improving': is_improving,
            'is_better_than_random': is_better,
            'confidence_level': confidence,
            'recommendation': recommendation,
            'current_success_rate': f"{current_success:.1%}",
            'baseline': "50%",
            'improvement': f"{(current_success - 0.5) * 100:+.1f}%"
        }
    
    def get_session_summary(self) -> Dict:
        """Get complete session summary"""
        
        health_info = self.get_learning_health_score()
        strategy_insights = self.get_strategy_insights()
        learning_indicators = self.get_learning_indicators()
        
        return {
            'total_interactions': self.total_interactions,
            'positive_feedback': self.positive_feedback_count,
            'negative_feedback': self.negative_feedback_count,
            'overall_success_rate': f"{self.current_performance:.1%}",
            'best_success_rate': f"{self.best_performance:.1%}",
            'health_score': health_info['health_score'],
            'health_status': health_info['health_status'],
            'health_details': health_info['details'],
            'strategy_performance': strategy_insights,
            'learning_indicators': learning_indicators,
            'data_quality': {
                'sufficient_for_analysis': len(self.session_rewards) >= 20,
                'samples_collected': len(self.session_rewards),
                'samples_needed': max(0, 20 - len(self.session_rewards))
            }
        }
    
    def save_metrics(self):
        """Save metrics to file"""
        data = {
            'total_interactions': self.total_interactions,
            'positive_count': self.positive_feedback_count,
            'negative_count': self.negative_feedback_count,
            'current_performance': self.current_performance,
            'best_performance': self.best_performance,
            'recent_rewards': list(self.session_rewards)[-100:],
            'recent_strategies': list(self.session_strategies)[-100:],
            'recent_q_values': list(self.session_q_values)[-100:],
            'recent_td_errors': list(self.session_td_errors)[-100:],
            'recent_epsilons': list(self.session_epsilons)[-100:]
        }
        
        with open(self.metrics_file, 'w') as f:
            json.dump(data, f, indent=2)
    
    def load_metrics(self):
        """Load metrics from file"""
        if self.metrics_file.exists():
            try:
                with open(self.metrics_file, 'r') as f:
                    data = json.load(f)
                
                self.total_interactions = data.get('total_interactions', 0)
                self.positive_feedback_count = data.get('positive_count', 0)
                self.negative_feedback_count = data.get('negative_count', 0)
                self.current_performance = data.get('current_performance', 0.5)
                self.best_performance = data.get('best_performance', 0.5)
                
                # Restore recent data
                for r in data.get('recent_rewards', []):
                    self.session_rewards.append(r)
                for s in data.get('recent_strategies', []):
                    self.session_strategies.append(s)
                for q in data.get('recent_q_values', []):
                    self.session_q_values.append(q)
                for td in data.get('recent_td_errors', []):
                    self.session_td_errors.append(td)
                for e in data.get('recent_epsilons', []):
                    self.session_epsilons.append(e)
                    
                print(f"✅ Loaded metrics: {self.total_interactions} interactions")
            except Exception as e:
                print(f"⚠️ Could not load metrics: {e}")
    
    def reset_session(self):
        """Reset session metrics"""
        self.session_rewards.clear()
        self.session_strategies.clear()
        self.session_q_values.clear()
        self.session_td_errors.clear()
        self.session_epsilons.clear()
        
        self.total_interactions = 0
        self.positive_feedback_count = 0
        self.negative_feedback_count = 0
        self.current_performance = 0.5
        
        print("🔄 Session metrics reset")
    
    def get_detailed_statistics(self) -> Dict:
        """Get detailed statistics for analysis"""
        
        if len(self.session_rewards) < 10:
            return {
                'insufficient_data': True,
                'message': 'Need at least 10 interactions for statistics'
            }
        
        rewards_array = np.array(list(self.session_rewards))
        
        return {
            'insufficient_data': False,
            'reward_statistics': {
                'mean': float(np.mean(rewards_array)),
                'std': float(np.std(rewards_array)),
                'min': float(np.min(rewards_array)),
                'max': float(np.max(rewards_array)),
                'median': float(np.median(rewards_array))
            },
            'q_value_statistics': {
                'mean': float(np.mean(list(self.session_q_values))) if self.session_q_values else 0.0,
                'std': float(np.std(list(self.session_q_values))) if self.session_q_values else 0.0,
                'trend': self._calculate_trend(list(self.session_q_values))
            },
            'td_error_statistics': {
                'mean': float(np.mean(list(self.session_td_errors))) if self.session_td_errors else 0.0,
                'std': float(np.std(list(self.session_td_errors))) if self.session_td_errors else 0.0,
                'trend': self._calculate_trend(list(self.session_td_errors))
            },
            'epsilon_statistics': {
                'current': self.session_epsilons[-1] if self.session_epsilons else 0.0,
                'start': self.session_epsilons[0] if self.session_epsilons else 0.0,
                'decay_rate': self._calculate_decay_rate()
            }
        }
    
    def _calculate_trend(self, values: List[float]) -> str:
        """Calculate trend direction"""
        if len(values) < 10:
            return 'insufficient_data'
        
        first_half = np.mean(values[:len(values)//2])
        second_half = np.mean(values[len(values)//2:])
        
        diff = second_half - first_half
        
        if abs(diff) < 0.1:
            return 'stable'
        elif diff > 0:
            return 'increasing'
        else:
            return 'decreasing'
    
    def _calculate_decay_rate(self) -> float:
        """Calculate epsilon decay rate"""
        if len(self.session_epsilons) < 2:
            return 0.0
        
        start_epsilon = self.session_epsilons[0]
        end_epsilon = self.session_epsilons[-1]
        
        if start_epsilon == 0:
            return 0.0
        
        decay_rate = (start_epsilon - end_epsilon) / start_epsilon
        return float(decay_rate)
    
    def get_performance_over_time(self, window_size: int = 20) -> Dict:
        """Get performance metrics over time with rolling windows"""
        
        if len(self.session_rewards) < window_size:
            return {
                'insufficient_data': True,
                'message': f'Need at least {window_size} interactions'
            }
        
        rewards = list(self.session_rewards)
        
        win_rates = []
        positions = []
        
        for i in range(window_size, len(rewards) + 1):
            window = rewards[i-window_size:i]
            win_rate = sum(1 for r in window if r > 0) / len(window)
            win_rates.append(win_rate)
            positions.append(i)
        
        return {
            'insufficient_data': False,
            'positions': positions,
            'win_rates': win_rates,
            'window_size': window_size,
            'final_win_rate': win_rates[-1] if win_rates else 0.0,
            'best_win_rate': max(win_rates) if win_rates else 0.0,
            'worst_win_rate': min(win_rates) if win_rates else 0.0
        }
