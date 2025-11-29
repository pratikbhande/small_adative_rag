# demo_manager.py
"""Demo Session Manager - Save and Load Pre-trained Sessions"""

import json
import pickle
from pathlib import Path
from typing import Dict, Optional
from datetime import datetime
from config import DEMO_DATA_PATH


class DemoSessionManager:
    """Manage pre-trained demo sessions"""
    
    def __init__(self):
        self.demo_path = DEMO_DATA_PATH
        self.demo_path.mkdir(parents=True, exist_ok=True)
    
    def save_demo_session(self, session_name: str, rag_system, description: str = ""):
        """Save current RAG system state as demo session"""
        
        session_dir = self.demo_path / session_name
        session_dir.mkdir(exist_ok=True)
        
        # Save metadata
        metadata = {
            'name': session_name,
            'description': description,
            'saved_at': datetime.now().isoformat(),
            'user_id': rag_system.user_id,
            'total_interactions': rag_system.rl_agent.metrics_tracker.total_interactions,
            'success_rate': rag_system.rl_agent.metrics_tracker.current_performance
        }
        
        with open(session_dir / 'metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        # Save RL agent state
        rag_system.rl_agent.save_state(session_dir / 'rl_state.pkl')
        
        # Save neural network
        rag_system.rl_agent.neural_bandit.save_model()
        
        # Save cluster data
        with open(session_dir / 'clusters.json', 'w') as f:
            json.dump(rag_system.classifier.clusters, f, indent=2)
        
        # Save metrics
        metrics = rag_system.get_metrics()
        with open(session_dir / 'metrics.json', 'w') as f:
            json.dump(metrics, f, indent=2)
        
        print(f"✅ Demo session '{session_name}' saved successfully!")
        return session_dir
    
    def load_demo_session(self, session_name: str, rag_system) -> bool:
        """Load pre-trained demo session into RAG system"""
        
        session_dir = self.demo_path / session_name
        
        if not session_dir.exists():
            print(f"❌ Demo session '{session_name}' not found")
            return False
        
        try:
            # Load metadata
            with open(session_dir / 'metadata.json', 'r') as f:
                metadata = json.load(f)
            
            # Load RL agent state
            rag_system.rl_agent.load_state(session_dir / 'rl_state.pkl')
            
            # Load neural network
            rag_system.rl_agent.neural_bandit.load_model()
            
            # Load cluster data
            with open(session_dir / 'clusters.json', 'r') as f:
                rag_system.classifier.clusters = json.load(f)
            
            print(f"✅ Demo session '{session_name}' loaded successfully!")
            print(f"   Interactions: {metadata['total_interactions']}")
            print(f"   Success Rate: {metadata['success_rate']:.2%}")
            
            return True
            
        except Exception as e:
            print(f"❌ Error loading demo session: {e}")
            return False
    
    def list_demo_sessions(self) -> list:
        """List all available demo sessions"""
        
        sessions = []
        
        for session_dir in self.demo_path.iterdir():
            if session_dir.is_dir():
                metadata_file = session_dir / 'metadata.json'
                if metadata_file.exists():
                    with open(metadata_file, 'r') as f:
                        metadata = json.load(f)
                    sessions.append(metadata)
        
        return sorted(sessions, key=lambda x: x['saved_at'], reverse=True)
    
    def get_session_analysis(self, session_name: str) -> Dict:
        """Get detailed analysis of a demo session"""
        
        session_dir = self.demo_path / session_name
        
        if not session_dir.exists():
            return {'error': 'Session not found'}
        
        # Load all data
        with open(session_dir / 'metadata.json', 'r') as f:
            metadata = json.load(f)
        
        with open(session_dir / 'metrics.json', 'r') as f:
            metrics = json.load(f)
        
        with open(session_dir / 'clusters.json', 'r') as f:
            clusters = json.load(f)
        
        # Compile analysis
        analysis = {
            'metadata': metadata,
            'performance': {
                'total_queries': metadata['total_interactions'],
                'success_rate': metadata['success_rate'],
                'learning_health': metrics.get('learning_health', {}),
                'strategy_performance': metrics.get('strategy_performance', {})
            },
            'clusters': {
                'total_clusters': len(clusters),
                'top_clusters': self._get_top_clusters(clusters),
                'cluster_details': clusters
            },
            'learning_progress': metrics.get('learning_history', {})
        }
        
        return analysis
    
    def _get_top_clusters(self, clusters: Dict, top_n: int = 5) -> list:
        """Get top N most used clusters"""
        
        cluster_counts = []
        for name, data in clusters.items():
            cluster_counts.append({
                'name': name,
                'count': len(data.get('queries', [])),
                'intent': data.get('intent', 'unknown'),
                'best_strategy': self._get_best_strategy_for_cluster_data(data)
            })
        
        return sorted(cluster_counts, key=lambda x: x['count'], reverse=True)[:top_n]
    
    def _get_best_strategy_for_cluster_data(self, cluster_data: Dict) -> Optional[str]:
        """Get best strategy from cluster data"""
        
        perf = cluster_data.get('strategy_performance', {})
        
        if not perf:
            return None
        
        best_strategy = None
        best_win_rate = 0.0
        
        for strategy, stats in perf.items():
            if stats['total'] >= 5:
                win_rate = stats['wins'] / stats['total']
                if win_rate > best_win_rate:
                    best_win_rate = win_rate
                    best_strategy = strategy
        
        return best_strategy if best_win_rate > 0.5 else None
