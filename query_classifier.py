# query_classifier.py
"""OpenAI-based Query classification - RELIABLE AND ACCURATE"""

import openai
from typing import Tuple, Dict
import json
from config import *
import hashlib
import os


# ENHANCED CLASSIFICATION PROMPT FOR OPENAI
CLASSIFICATION_PROMPT = """You are an expert at analyzing user queries. Classify this query across THREE dimensions with precision.

QUERY: "{query}"

DIMENSION 1 - INTENT (choose ONE):

- definition - User wants to know WHAT something IS
  Examples: "What is X?", "Define Y", "What does Z mean?"
  
- explanation - User wants to understand HOW or WHY something works
  Examples: "How does X work?", "Why does Y happen?", "Explain Z"
  
- procedure - User wants STEP-BY-STEP instructions
  Examples: "How to do X?", "Steps for Y", "Guide to Z"
  
- comparison - User wants DIFFERENCES or SIMILARITIES
  Examples: "X vs Y", "Compare A and B", "Difference between"
  
- analysis - User wants EVALUATION or CRITICAL THINKING
  Examples: "Analyze X", "Evaluate Y", "Impact of Z"
  
- factual - User wants SPECIFIC FACTS or DATA
  Examples: "When did X?", "List all Y", "What is the value of Z?"

DIMENSION 2 - DEPTH (how detailed):

- surface - Quick, brief answer (1-2 sentences)
- moderate - Standard explanation (3-5 sentences)
- comprehensive - Detailed, thorough (6+ sentences)

DIMENSION 3 - SCOPE (how focused):

- specific - Narrow, single concept
- broad - Wide-ranging, multiple aspects

CLASSIFICATION RULES:

→ "What is" / "Define" → definition
→ "How to" / "Steps" → procedure
→ "Why" / "How does" / "Explain" → explanation
→ "Compare" / "vs" / "difference" → comparison
→ "Analyze" / "Evaluate" → analysis
→ "When" / "Where" / "List" → factual

Respond with ONLY valid JSON:
{{"intent": "...", "depth": "...", "scope": "..."}}"""


class LocalQueryClassifier:
    """OpenAI-based query classification for reliable clustering"""
    
    def __init__(self, user_id: str):
        self.user_id = user_id
        self.data_dir = RL_DATA_PATH / f"clusters_{user_id}"
        self.data_dir.mkdir(parents=True, exist_ok=True)
        
        self.clusters_file = self.data_dir / "query_clusters.json"
        self.clusters = self._load_clusters()
        
        # Classification cache
        self.classification_cache = {}
        
        # Initialize OpenAI
        openai_key = os.environ.get('OPENAI_API_KEY') or OPENAI_API_KEY
        if not openai_key or openai_key == "your-openai-api-key-here":
            print("⚠️ WARNING: OpenAI API key not set!")
            print("Set it in config.py or environment variable OPENAI_API_KEY")
            self.openai_available = False
        else:
            self.client = openai.OpenAI(api_key=openai_key)
            self.openai_available = True
            print(f"✅ OpenAI client initialized for classification")
    
    def _load_clusters(self) -> Dict:
        """Load existing clusters"""
        if self.clusters_file.exists():
            with open(self.clusters_file, 'r') as f:
                return json.load(f)
        return {}
    
    def _save_clusters(self):
        """Save clusters"""
        with open(self.clusters_file, 'w') as f:
            json.dump(self.clusters, f, indent=2)
    
    def _get_query_hash(self, query: str) -> str:
        """Get hash of query for caching"""
        return hashlib.md5(query.lower().strip().encode()).hexdigest()[:8]
    
    def classify_query(self, query: str) -> Tuple[str, Dict]:
        """
        Classify query using OpenAI GPT
        Returns: (cluster_name, cluster_info)
        """
        
        query_hash = self._get_query_hash(query)
        
        # Check cache first
        if query_hash in self.classification_cache:
            cached = self.classification_cache[query_hash]
            intent = cached['intent']
            depth = cached['depth']
            scope = cached['scope']
            print(f"📦 Cached: {intent}_{depth}_{scope}")
        else:
            # Classify with OpenAI or fallback
            if self.openai_available:
                intent, depth, scope = self._openai_classification(query)
            else:
                intent, depth, scope = self._intelligent_fallback(query)
            
            # Cache the result
            self.classification_cache[query_hash] = {
                'intent': intent,
                'depth': depth,
                'scope': scope
            }
            
            print(f"🤖 Classified: {intent}_{depth}_{scope}")
        
        # Create cluster name
        cluster_name = f"{intent}_{depth}_{scope}"
        
        # Initialize cluster if new
        if cluster_name not in self.clusters:
            self.clusters[cluster_name] = {
                'queries': [],
                'strategy_performance': {},
                'intent': intent,
                'depth': depth,
                'scope': scope
            }
            print(f"✨ New cluster: {cluster_name}")
        
        # Add query to cluster
        if query not in self.clusters[cluster_name]['queries']:
            self.clusters[cluster_name]['queries'].append(query)
            if len(self.clusters[cluster_name]['queries']) > 50:
                self.clusters[cluster_name]['queries'] = self.clusters[cluster_name]['queries'][-50:]
        
        self._save_clusters()
        
        cluster_info = {
            'name': cluster_name,
            'intent': intent,
            'depth': depth,
            'scope': scope,
            'query_count': len(self.clusters[cluster_name]['queries']),
            'feature_embedding': self._get_feature_embedding(intent, depth, scope)
        }
        
        return cluster_name, cluster_info
    
    def _openai_classification(self, query: str) -> Tuple[str, str, str]:
        """
        Use OpenAI GPT-4 mini for accurate classification
        Returns: (intent, depth, scope)
        """
        
        prompt = CLASSIFICATION_PROMPT.format(query=query)
        
        try:
            response = self.client.chat.completions.create(
                model="gpt-4o-mini",  # Fast and cheap
                messages=[
                    {
                        "role": "system",
                        "content": "You are a precise query classification expert. Always respond with valid JSON only."
                    },
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                temperature=0.1,  # Low for consistency
                max_tokens=100,
                response_format={"type": "json_object"}  # Force JSON response
            )
            
            content = response.choices[0].message.content.strip()
            
            # Parse JSON
            classification = json.loads(content)
            
            intent = classification.get('intent', '').lower()
            depth = classification.get('depth', '').lower()
            scope = classification.get('scope', '').lower()
            
            # Validate
            if intent not in INTENT_TYPES:
                print(f"⚠️ Invalid intent '{intent}', using fallback")
                return self._intelligent_fallback(query)
            
            if depth not in DEPTH_LEVELS:
                depth = 'moderate'
            
            if scope not in SCOPE_TYPES:
                scope = 'specific'
            
            return intent, depth, scope
        
        except Exception as e:
            print(f"❌ OpenAI classification error: {e}")
            return self._intelligent_fallback(query)
    
    def _get_feature_embedding(self, intent: str, depth: str, scope: str) -> list:
        """Get multi-hot encoding"""
        embedding = []
        
        # Intent one-hot (6 dimensions)
        intent_vec = [0.0] * len(INTENT_TYPES)
        if intent in INTENT_TYPES:
            intent_vec[INTENT_TYPES.index(intent)] = 1.0
        embedding.extend(intent_vec)
        
        # Depth one-hot (3 dimensions)
        depth_vec = [0.0] * len(DEPTH_LEVELS)
        if depth in DEPTH_LEVELS:
            depth_vec[DEPTH_LEVELS.index(depth)] = 1.0
        embedding.extend(depth_vec)
        
        # Scope one-hot (2 dimensions)
        scope_vec = [0.0] * len(SCOPE_TYPES)
        if scope in SCOPE_TYPES:
            scope_vec[SCOPE_TYPES.index(scope)] = 1.0
        embedding.extend(scope_vec)
        
        return embedding  # Total: 11 dimensions
    
    def record_strategy_performance(self, cluster_name: str, strategy: str, reward: float):
        """Record strategy performance"""
        if cluster_name not in self.clusters:
            return
        
        perf = self.clusters[cluster_name]['strategy_performance']
        
        if strategy not in perf:
            perf[strategy] = {'total': 0, 'wins': 0, 'reward_sum': 0.0}
        
        perf[strategy]['total'] += 1
        perf[strategy]['reward_sum'] += reward
        if reward > 0:
            perf[strategy]['wins'] += 1
        
        self._save_clusters()
    
    def get_best_strategy_for_cluster(self, cluster_name: str):
        """Get best strategy for cluster"""
        if cluster_name not in self.clusters:
            return None
        
        perf = self.clusters[cluster_name]['strategy_performance']
        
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
    
    def get_cluster_stats(self) -> Dict:
        """Get cluster statistics"""
        stats = {}
        
        for cluster_name, cluster_data in self.clusters.items():
            strategy_perf = {}
            for strategy, perf in cluster_data['strategy_performance'].items():
                if perf['total'] > 0:
                    strategy_perf[strategy] = {
                        'uses': perf['total'],
                        'wins': perf['wins'],
                        'win_rate': round(perf['wins'] / perf['total'], 3),
                        'avg_reward': round(perf['reward_sum'] / perf['total'], 3)
                    }
            
            stats[cluster_name] = {
                'intent': cluster_data.get('intent', 'unknown'),
                'depth': cluster_data.get('depth', 'unknown'),
                'scope': cluster_data.get('scope', 'unknown'),
                'query_count': len(cluster_data['queries']),
                'example_queries': cluster_data['queries'][-3:] if cluster_data['queries'] else [],
                'strategy_performance': strategy_perf,
                'best_strategy': self.get_best_strategy_for_cluster(cluster_name)
            }
        
        return stats
    
    def get_cluster_distribution(self) -> Dict:
        """Get distribution across intents"""
        distribution = {intent: 0 for intent in INTENT_TYPES}
        
        for cluster_data in self.clusters.values():
            intent = cluster_data.get('intent', 'unknown')
            if intent in distribution:
                distribution[intent] += len(cluster_data['queries'])
        
        return distribution
    
    def clear_cache(self):
        """Clear cache"""
        self.classification_cache.clear()
        print("🗑️ Cache cleared")
