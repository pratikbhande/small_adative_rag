# training_engine.py
"""Automated Training Engine with Intelligent Evaluation and Checkpoint Tracking"""

import time
from typing import Dict, List, Callable
from config import *
import json
from pathlib import Path
from datetime import datetime


class AutoTrainer:
    """Automated training system with checkpoint tracking"""
    
    def __init__(self, rag_system, progress_callback: Callable = None):
        self.rag_system = rag_system
        self.progress_callback = progress_callback
        
        # Checkpoint tracking
        self.checkpoint_file = BASE_DIR / CHECKPOINT_METRICS_FILE
        self.checkpoint_data = self._load_checkpoints()
        
        self.training_session = {
            'start_time': None,
            'end_time': None,
            'total_queries': 0,
            'correct_predictions': 0,
            'partial_predictions': 0,
            'incorrect_predictions': 0,
            'intent_breakdown': {},
            'strategy_breakdown': {},
            'learning_progression': [],
            'checkpoints': []  # NEW: Track checkpoints
        }
    
    def _load_checkpoints(self) -> Dict:
        """Load existing checkpoint data"""
        if self.checkpoint_file.exists():
            with open(self.checkpoint_file, 'r') as f:
                return json.load(f)
        return {'checkpoints': [], 'sessions': []}
    
    def _save_checkpoints(self):
        """Save checkpoint data"""
        with open(self.checkpoint_file, 'w') as f:
            json.dump(self.checkpoint_data, f, indent=2)
    
    def train(self, queries: List[Dict], save_session_name: str = None) -> Dict:
        """Run automated training with checkpoint tracking"""
        
        self.training_session['start_time'] = datetime.now().isoformat()
        self.training_session['total_queries'] = len(queries)
        
        print(f"\n{'='*60}")
        print(f"🚀 STARTING AUTOMATED TRAINING")
        print(f"{'='*60}")
        print(f"Total Queries: {len(queries)}")
        print(f"Checkpoints: {TRAINING_QUERY_COUNTS}")
        print(f"Session: {save_session_name or 'Unnamed'}")
        print(f"{'='*60}\n")

        num_queries = len(queries)
        self.rag_system.rl_agent.set_adaptive_epsilon(num_queries)
        print(f"{'='*60}\n")
        
        for idx, query_data in enumerate(queries):
            query_text = query_data['query']
            intent = query_data['intent']
            expected_strategies = query_data['expected_strategies']
            
            # Progress update
            progress = (idx + 1) / len(queries)
            if self.progress_callback:
                self.progress_callback(progress, f"Processing query {idx+1}/{len(queries)}: {intent}")
            
            print(f"\n[{idx+1}/{len(queries)}] Intent: {intent}")
            print(f"Query: {query_text[:80]}...")
            
            try:
                # Get response from RAG
                answer, metadata = self.rag_system.query(query_text)
                
                selected_strategy = metadata['strategy']
                
                print(f"Selected: {selected_strategy}")
                print(f"Expected: {expected_strategies}")
                
                # Evaluate with better reward shaping
                evaluation = self._evaluate_strategy_selection(
                    selected_strategy,
                    expected_strategies,
                    intent
                )
                
                reward = evaluation['reward']
                evaluation_type = evaluation['type']
                
                print(f"Evaluation: {evaluation_type} (Reward: {reward:+.1f})")
                
                # Submit feedback - THIS IS THE KEY FIX
                feedback_result = self.rag_system.submit_feedback(reward)
                
                # Record session data
                self._record_training_step(
                    query_text,
                    intent,
                    selected_strategy,
                    expected_strategies,
                    evaluation,
                    metadata
                )
                
                # Check for checkpoint
                queries_processed = idx + 1
                if queries_processed in TRAINING_QUERY_COUNTS:
                    self._record_checkpoint(queries_processed)
                
                time.sleep(AUTO_TRAINING_DELAY)
                
            except Exception as e:
                print(f"❌ Error processing query: {e}")
                continue
        
        self.training_session['end_time'] = datetime.now().isoformat()
        
        # Generate report
        report = self._generate_training_report()
        
        # Save session
        if save_session_name:
            self._save_training_session(save_session_name, report)
        
        # Save checkpoint data
        self.checkpoint_data['sessions'].append({
            'name': save_session_name or 'unnamed',
            'timestamp': self.training_session['start_time'],
            'total_queries': len(queries),
            'accuracy': report['overall_performance']['overall_accuracy']
        })
        self._save_checkpoints()
        
        print(f"\n{'='*60}")
        print(f"✅ TRAINING COMPLETE")
        print(f"{'='*60}")
        print(f"Correct: {report['overall_performance']['correct_predictions']}")
        print(f"Partial: {report['overall_performance']['partial_predictions']}")
        print(f"Incorrect: {report['overall_performance']['incorrect_predictions']}")
        print(f"Overall Accuracy: {report['overall_performance']['overall_accuracy']:.1%}")
        print(f"{'='*60}\n")
        
        return report
    
    def _evaluate_strategy_selection(self, selected: str, expected: List[str], intent: str) -> Dict:
        """Evaluate with STABLE reward shaping - reduces variance for drift detection"""
        
        rules = INTENT_STRATEGY_RULES.get(intent, {})
        primary = rules.get('primary', [])
        acceptable = rules.get('acceptable', [])
        family = rules.get('family', [])
        
        # Perfect match - highest reward
        if selected in primary:
            return {
                'reward': REWARD_SHAPING['correct_primary'],
                'type': '✅ PERFECT',
                'details': f"Optimal strategy for {intent}",
                'category': 'correct'
            }
        
        # Acceptable alternative - good positive reward
        elif selected in acceptable:
            return {
                'reward': REWARD_SHAPING['correct_acceptable'],
                'type': '✅ GOOD',
                'details': f"Acceptable for {intent}",
                'category': 'correct'  # Changed from 'partial' to 'correct'
            }
        
        # Right family, wrong specific choice - neutral (not penalty!)
        elif selected in family:
            return {
                'reward': REWARD_SHAPING['wrong_family'],
                'type': '⚠️ CLOSE',
                'details': f"Right direction for {intent}",
                'category': 'partial'
            }
        
        # Completely wrong - small penalty
        else:
            return {
                'reward': REWARD_SHAPING['wrong_strategy'],
                'type': '❌ MISS',
                'details': f"Wrong for {intent}",
                'category': 'incorrect'
            }
    
    def _record_checkpoint(self, queries_processed: int):
        """Record checkpoint metrics"""
        
        metrics = self.rag_system.get_metrics()
        
        checkpoint = {
            'queries_processed': queries_processed,
            'timestamp': datetime.now().isoformat(),
            'accuracy': (self.training_session['correct_predictions'] + 
                        0.5 * self.training_session['partial_predictions']) / queries_processed,
            'strict_accuracy': self.training_session['correct_predictions'] / queries_processed,
            'success_rate': metrics.get('success_rate', 0),
            'epsilon': metrics.get('current_epsilon', 0),
            'neural_network': {
                'training_steps': metrics['neural_network'].get('training_steps', 0),
                'recent_loss': metrics['neural_network'].get('recent_loss', 0),
                'buffer_size': metrics['neural_network'].get('buffer_size', 0)
            },
            'strategy_performance': metrics.get('strategy_performance', {})
        }
        
        self.training_session['checkpoints'].append(checkpoint)
        self.checkpoint_data['checkpoints'].append(checkpoint)
        
        print(f"\n📊 CHECKPOINT @ {queries_processed} queries:")
        print(f"   Accuracy: {checkpoint['accuracy']:.2%}")
        print(f"   Epsilon: {checkpoint['epsilon']:.3f}")
        print(f"   NN Loss: {checkpoint['neural_network']['recent_loss']:.4f}")
    
    def _record_training_step(self, query: str, intent: str, strategy: str, 
                             expected: List[str], evaluation: Dict, metadata: Dict):
        """Record training step data"""
        
        category = evaluation['category']
        
        if category == 'correct':
            self.training_session['correct_predictions'] += 1
        elif category == 'partial':
            self.training_session['partial_predictions'] += 1
        else:
            self.training_session['incorrect_predictions'] += 1
        
        # Intent breakdown
        if intent not in self.training_session['intent_breakdown']:
            self.training_session['intent_breakdown'][intent] = {
                'total': 0, 'correct': 0, 'partial': 0, 'incorrect': 0
            }
        
        self.training_session['intent_breakdown'][intent]['total'] += 1
        self.training_session['intent_breakdown'][intent][category] += 1
        
        # Strategy breakdown
        if strategy not in self.training_session['strategy_breakdown']:
            self.training_session['strategy_breakdown'][strategy] = {
                'total': 0, 'correct': 0, 'partial': 0, 'incorrect': 0
            }
        
        self.training_session['strategy_breakdown'][strategy]['total'] += 1
        self.training_session['strategy_breakdown'][strategy][category] += 1
        
        # Learning progression
        current_total = (self.training_session['correct_predictions'] + 
                        self.training_session['partial_predictions'] + 
                        self.training_session['incorrect_predictions'])
        
        accuracy = (self.training_session['correct_predictions'] + 
                   0.5 * self.training_session['partial_predictions']) / current_total
        
        self.training_session['learning_progression'].append({
            'step': current_total,
            'accuracy': accuracy,
            'reward': evaluation['reward'],
            'strategy': strategy,
            'intent': intent
        })
    
    def _generate_training_report(self) -> Dict:
        """Generate comprehensive training report"""
        
        total = (self.training_session['correct_predictions'] + 
                self.training_session['partial_predictions'] + 
                self.training_session['incorrect_predictions'])
        
        overall_accuracy = (
            (self.training_session['correct_predictions'] + 
             0.5 * self.training_session['partial_predictions']) / total
        ) if total > 0 else 0
        
        report = {
            'session_info': {
                'start_time': self.training_session['start_time'],
                'end_time': self.training_session['end_time'],
                'duration_seconds': self._calculate_duration(),
                'total_queries': self.training_session['total_queries']
            },
            'overall_performance': {
                'correct_predictions': self.training_session['correct_predictions'],
                'partial_predictions': self.training_session['partial_predictions'],
                'incorrect_predictions': self.training_session['incorrect_predictions'],
                'overall_accuracy': overall_accuracy,
                'strict_accuracy': self.training_session['correct_predictions'] / total if total > 0 else 0
            },
            'intent_breakdown': self._format_intent_breakdown(),
            'strategy_breakdown': self._format_strategy_breakdown(),
            'learning_progression': self.training_session['learning_progression'],
            'checkpoints': self.training_session['checkpoints'],  # NEW
            'final_metrics': self.rag_system.get_metrics()
        }
        
        return report
    
    def _format_intent_breakdown(self) -> Dict:
        """Format intent performance"""
        formatted = {}
        
        for intent, stats in self.training_session['intent_breakdown'].items():
            total = stats['total']
            if total > 0:
                formatted[intent] = {
                    'total_queries': total,
                    'correct': stats['correct'],
                    'partial': stats['partial'],
                    'incorrect': stats['incorrect'],
                    'accuracy': (stats['correct'] + 0.5 * stats['partial']) / total,
                    'strict_accuracy': stats['correct'] / total
                }
        
        return formatted
    
    def _format_strategy_breakdown(self) -> Dict:
        """Format strategy usage"""
        formatted = {}
        
        for strategy, stats in self.training_session['strategy_breakdown'].items():
            total = stats['total']
            if total > 0:
                formatted[strategy] = {
                    'times_selected': total,
                    'correct': stats['correct'],
                    'partial': stats['partial'],
                    'incorrect': stats['incorrect'],
                    'success_rate': (stats['correct'] + 0.5 * stats['partial']) / total
                }
        
        return formatted
    
    def _calculate_duration(self) -> float:
        """Calculate training duration"""
        try:
            start = datetime.fromisoformat(self.training_session['start_time'])
            end = datetime.fromisoformat(self.training_session['end_time'])
            return (end - start).total_seconds()
        except:
            return 0.0
    
    def _save_training_session(self, session_name: str, report: Dict):
        """Save training session"""
        
        from demo_manager import DemoSessionManager
        
        demo_manager = DemoSessionManager()
        demo_manager.save_demo_session(
            session_name=session_name,
            rag_system=self.rag_system,
            description=f"Auto-trained {report['session_info']['total_queries']} queries - Accuracy: {report['overall_performance']['overall_accuracy']:.1%}"
        )
        
        report_file = Path(f"./data/demo_sessions/{session_name}/training_report.json")
        with open(report_file, 'w') as f:
            json.dump(report, f, indent=2)
        
        print(f"\n✅ Training session '{session_name}' saved!")
    
    def get_checkpoint_visualization_data(self) -> Dict:
        """Get data for checkpoint visualization"""
        return {
            'checkpoints': self.checkpoint_data['checkpoints'],
            'sessions': self.checkpoint_data['sessions']
        }