# ollama_rag.py
"""Local Adaptive RAG System using Ollama Gemma 3:1b with STREAMING"""

import ollama
from typing import Dict, Tuple, List, Generator
import time
from vector_store_local import LocalVectorStore
from query_classifier import LocalQueryClassifier
from local_embeddings import LocalEmbeddings
from reinforcement_learning import EnhancedRLAgent
from processor import TextProcessor
from config import *


# ENHANCED Strategy Prompts - MUCH MORE DISTINCTIVE
STRATEGY_PROMPTS = {
    "concise": """You MUST answer in EXACTLY ONE sentence. No more than 20 words.

Context: {context}

Question: {question}

ONE SENTENCE ONLY:""",

    "detailed": """Provide a comprehensive, thorough explanation with full details. Use 4-6 sentences minimum. Include background, explanation, and implications.

Context: {context}

Question: {question}

Detailed comprehensive answer:""",

    "structured": """Answer using EXACTLY this format:

1. MAIN POINT: [one sentence]
2. KEY DETAILS: [bullet points]
3. SUMMARY: [one sentence]

Context: {context}

Question: {question}

Structured answer:""",

    "example_driven": """Start with "For example," and provide 2-3 CONCRETE examples to illustrate the concept. Each example should be specific and detailed.

Context: {context}

Question: {question}

Answer with examples:""",

    "analytical": """Provide analytical breakdown in this format:

ANALYSIS:
- Root cause: [explain]
- Key factors: [list and explain]
- Implications: [analyze]
- Conclusion: [synthesize]

Context: {context}

Question: {question}

Analytical answer:"""
}


class LocalAdaptiveRAG:
    """Local Adaptive RAG using Ollama chat 3:1b with streaming"""
    
    def __init__(self, user_id: str):
        self.user_id = user_id
        
        print("🚀 Initializing Local Adaptive RAG System...")
        print(f"   User ID: {user_id}")
        print(f"   Model: {OLLAMA_MODEL}")
        
        # Initialize components
        self.vector_store = LocalVectorStore(user_id)
        self.embeddings = LocalEmbeddings()
        self.classifier = LocalQueryClassifier(user_id)
        self.rl_agent = EnhancedRLAgent(user_id)
        self.processor = TextProcessor()
        
        self.current_context = None
        
        print("✅ Local Adaptive RAG System initialized!")
    
    def index_document(self, file_content: str) -> int:
        """Process and index document"""
        try:
            start_time = time.time()
            chunks = self.processor.process_file(file_content)
            self.vector_store.add_documents(chunks)
            duration = time.time() - start_time
            
            print(f"✅ Indexed {len(chunks)} chunks in {duration:.2f}s")
            return len(chunks)
        except Exception as e:
            print(f"❌ Error indexing document: {e}")
            raise
    
    def query(self, user_query: str, stream: bool = False) -> Tuple[str, Dict]:
        """Process query with local Ollama model"""
        try:
            start_time = time.time()
            
            processed_query = self.processor.preprocess_query(user_query)
            
            # Step 1: Classify query
            cluster_start = time.time()
            cluster_name, cluster_info = self.classifier.classify_query(processed_query)
            cluster_time = time.time() - cluster_start
            
            # Step 2: Get best strategy from cluster history
            best_strategy = self.classifier.get_best_strategy_for_cluster(cluster_name)
            
            # Step 3: Extract features
            features = self.rl_agent.extract_features(
                processed_query,
                cluster_info['feature_embedding'],
                cluster_name
            )
            
            # Step 4: Select strategy using RL
            strategy_start = time.time()
            strategy, top_k, selection_info = self.rl_agent.select_strategy(
                processed_query,
                cluster_info['feature_embedding'],
                cluster_name,
                best_strategy
            )
            strategy_time = time.time() - strategy_start
            
            # Step 5: Retrieve documents
            retrieval_start = time.time()
            retrieved_docs = self.vector_store.search(processed_query, top_k=top_k)
            retrieval_time = time.time() - retrieval_start
            
            if not retrieved_docs:
                total_time = time.time() - start_time
                return "I couldn't find relevant information. Please index some documents first.", {
                    "strategy": strategy,
                    "retrieved_docs": [],
                    "cluster_name": cluster_name,
                    "cluster_info": cluster_info,
                    "selection_info": selection_info,
                    "timing": {
                        "total": round(total_time * 1000, 2),
                        "classification": round(cluster_time * 1000, 2),
                        "strategy_selection": round(strategy_time * 1000, 2),
                        "retrieval": round(retrieval_time * 1000, 2),
                        "generation": 0
                    }
                }
            
            # Step 6: Generate response using Ollama
            generation_start = time.time()
            context = "\n\n".join([doc['content'] for doc in retrieved_docs])
            
            prompt = STRATEGY_PROMPTS[strategy].format(
                context=context,
                question=processed_query
            )
            
            # Call Ollama (non-streaming for now, streaming in next version)
            response = ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{'role': 'user', 'content': prompt}],
                options={'temperature': OLLAMA_TEMPERATURE}
            )
            
            answer = response['message']['content']
            generation_time = time.time() - generation_start
            
            total_time = time.time() - start_time
            
            # Store context for feedback
            self.current_context = {
                'query': processed_query,
                'strategy': strategy,
                'response': answer,
                'cluster_name': cluster_name,
                'features': features,
                'selection_info': selection_info
            }
            
            metadata = {
                "strategy": strategy,
                "top_k": top_k,
                "retrieved_docs": [doc['content'][:150] for doc in retrieved_docs],
                "cluster_name": cluster_name,
                "cluster_info": cluster_info,
                "selection_info": selection_info,
                "best_strategy": best_strategy,
                "timing": {
                    "total": round(total_time * 1000, 2),
                    "classification": round(cluster_time * 1000, 2),
                    "strategy_selection": round(strategy_time * 1000, 2),
                    "retrieval": round(retrieval_time * 1000, 2),
                    "generation": round(generation_time * 1000, 2)
                }
            }
            
            return answer, metadata
        
        except Exception as e:
            print(f"❌ Error processing query: {e}")
            raise
    
    def query_stream(self, user_query: str) -> Generator[Tuple[str, Dict], None, None]:
        """Process query with streaming response"""
        try:
            processed_query = self.processor.preprocess_query(user_query)
            
            # Classification and retrieval (same as non-streaming)
            cluster_name, cluster_info = self.classifier.classify_query(processed_query)
            best_strategy = self.classifier.get_best_strategy_for_cluster(cluster_name)
            features = self.rl_agent.extract_features(processed_query, cluster_info['feature_embedding'])
            
            strategy, top_k, selection_info = self.rl_agent.select_strategy(
                processed_query,
                cluster_info['feature_embedding'],
                cluster_name,
                best_strategy
            )
            
            retrieved_docs = self.vector_store.search(processed_query, top_k=top_k)
            
            if not retrieved_docs:
                yield "I couldn't find relevant information. Please index some documents first.", {
                    "strategy": strategy,
                    "cluster_name": cluster_name,
                    "selection_info": selection_info
                }
                return
            
            context = "\n\n".join([doc['content'] for doc in retrieved_docs])
            prompt = STRATEGY_PROMPTS[strategy].format(context=context, question=processed_query)
            
            # Stream from Ollama
            full_response = ""
            
            for chunk in ollama.chat(
                model=OLLAMA_MODEL,
                messages=[{'role': 'user', 'content': prompt}],
                options={'temperature': OLLAMA_TEMPERATURE},
                stream=True
            ):
                chunk_text = chunk['message']['content']
                full_response += chunk_text
                
                yield chunk_text, {
                    "strategy": strategy,
                    "cluster_name": cluster_name,
                    "selection_info": selection_info,
                    "streaming": True
                }
            
            # Store context for feedback
            self.current_context = {
                'query': processed_query,
                'strategy': strategy,
                'response': full_response,
                'cluster_name': cluster_name,
                'features': features,
                'selection_info': selection_info
            }
            
        except Exception as e:
            print(f"❌ Error in streaming query: {e}")
            yield f"Error: {e}", {}
    
    def submit_feedback(self, feedback: int) -> Dict:
        """Submit user feedback - SAFE VERSION"""
        if self.current_context is None:
            return {"error": "No active query", "recorded": False}
        
        try:
            # Log feedback
            print(f"\n{'='*60}")
            print(f"📝 FEEDBACK: {'👍 Positive' if feedback > 0 else '👎 Negative'}")
            print(f"   Query: {self.current_context['query'][:50]}...")
            print(f"   Strategy: {self.current_context['strategy']}")
            print(f"{'='*60}")
            
            result = self.rl_agent.record_feedback(
                query=self.current_context['query'],
                strategy=self.current_context['strategy'],
                response=self.current_context['response'],
                feedback=feedback,
                cluster_name=self.current_context['cluster_name'],
                features=self.current_context['features'],
                selection_info=self.current_context.get('selection_info')
            )
            
            reward = POSITIVE_REWARD if feedback > 0 else NEGATIVE_REWARD
            self.classifier.record_strategy_performance(
                self.current_context['cluster_name'],
                self.current_context['strategy'],
                reward
            )
            
            # SAFE: Log training status with proper None checks
            if result and isinstance(result, dict):
                training_result = result.get('training_result')
                if training_result and isinstance(training_result, dict) and training_result.get('trained'):
                    print(f"✅ NEURAL NETWORK TRAINED!")
                    print(f"   Loss: {training_result.get('loss', 0):.4f}")
                    print(f"   Buffer: {training_result.get('buffer_size', 0)}")
                    print(f"   New ε: {result.get('new_epsilon', 0):.3f}")
                else:
                    print(f"⏳ Training pending...")
                    if training_result:
                        print(f"   Buffer: {training_result.get('buffer_size', 0)}/{MIN_BUFFER_FOR_TRAINING}")
            print(f"{'='*60}\n")
            
            return {
                "recorded": True,
                "drift_detected": result.get('drift_detected', False) if result else False,
                "strategy": self.current_context['strategy'],
                "training_result": result.get('training_result') if result else {},
                "new_epsilon": result.get('new_epsilon', self.rl_agent.epsilon) if result else self.rl_agent.epsilon
            }
            
        except Exception as e:
            print(f"❌ Error in submit_feedback: {e}")
            import traceback
            traceback.print_exc()
            return {
                "error": str(e),
                "recorded": False,
                "training_result": {}
            }
    
    def get_metrics(self) -> Dict:
        """Get comprehensive metrics"""
        metrics = self.rl_agent.get_performance_metrics()
        metrics['cluster_stats'] = self.classifier.get_cluster_stats()
        metrics['learning_history'] = self.rl_agent.get_learning_history()
        
        # Add neural network metrics separately
        nn_metrics = self.rl_agent.neural_bandit.get_training_metrics()
        metrics['neural_network_metrics'] = nn_metrics
        
        return metrics
    
    def clear_documents(self):
        """Clear all documents"""
        self.vector_store.clear_collection()