"""Intelligent Query Generator using OpenAI"""

import openai
from typing import List, Dict, Tuple
import json
import random  # 🔧 NEW: For shuffling
from config import OPENAI_API_KEY, OPENAI_MODEL, INTENT_TYPES

openai.api_key = OPENAI_API_KEY


class QueryGenerator:
    """Generate diverse, high-quality queries from document content"""
    
    def __init__(self):
        self.client = openai.OpenAI(api_key=OPENAI_API_KEY)
    
    def generate_training_queries(self, document_content: str, num_queries: int) -> List[Dict]:
        """
        Generate diverse queries across all intents WITH SHUFFLING
        Returns: List of {query, intent, expected_strategy}
        """
        
        # Calculate distribution
        queries_per_intent = num_queries // len(INTENT_TYPES)
        remainder = num_queries % len(INTENT_TYPES)
        
        all_queries = []
        
        for i, intent in enumerate(INTENT_TYPES):
            count = queries_per_intent + (1 if i < remainder else 0)
            
            queries = self._generate_queries_for_intent(
                document_content, 
                intent, 
                count
            )
            all_queries.extend(queries)
        
        # 🔧 CRITICAL FIX: Shuffle queries for interleaved training!
        # This prevents catastrophic forgetting and enables proper generalization
        random.shuffle(all_queries)
        
        print(f"\n✅ Generated {len(all_queries)} queries (SHUFFLED for better learning)")
        print(f"   Intent distribution:")
        for intent in INTENT_TYPES:
            count = sum(1 for q in all_queries if q['intent'] == intent)
            print(f"   - {intent}: {count} queries")
        print()
        
        return all_queries
    
    def _generate_queries_for_intent(self, document: str, intent: str, count: int) -> List[Dict]:
        """Generate specific number of queries for one intent"""
        
        prompt = self._create_generation_prompt(document, intent, count)
        
        try:
            response = self.client.chat.completions.create(
                model=OPENAI_MODEL,
                messages=[
                    {"role": "system", "content": "You are an expert at generating diverse, high-quality questions from documents."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.8,
                max_tokens=1000
            )
            
            content = response.choices[0].message.content.strip()
            
            # Parse JSON response
            try:
                if '```json' in content:
                    content = content.split('```json')[1].split('```')[0].strip()
                elif '```' in content:
                    content = content.split('```')[1].split('```')[0].strip()
                
                queries_data = json.loads(content)
                queries = queries_data.get('queries', [])
            except:
                # Fallback: extract lines
                queries = [
                    line.strip().lstrip('1234567890.- ') 
                    for line in content.split('\n') 
                    if line.strip() and len(line.strip()) > 10
                ]
            
            # Format queries
            formatted_queries = []
            for q in queries[:count]:
                if isinstance(q, dict):
                    query_text = q.get('query', q.get('question', ''))
                else:
                    query_text = str(q)
                
                if query_text:
                    formatted_queries.append({
                        'query': query_text,
                        'intent': intent,
                        'expected_strategies': self._get_expected_strategies(intent)
                    })
            
            return formatted_queries
            
        except Exception as e:
            print(f"Error generating queries for {intent}: {e}")
            # Fallback generic queries
            return self._generate_fallback_queries(intent, count)
    
    def _create_generation_prompt(self, document: str, intent: str, count: int) -> str:
        """Create prompt for OpenAI"""
        
        intent_instructions = {
            "definition": "Generate questions asking 'What is...?', 'Define...', 'What does X mean?'",
            "explanation": "Generate questions asking 'How does...?', 'Why...?', 'Explain...'",
            "procedure": "Generate questions asking 'How to...?', 'What are the steps...?', 'Guide for...'",
            "comparison": "Generate questions asking 'Compare...', 'Difference between...', 'X vs Y'",
            "analysis": "Generate questions asking 'Analyze...', 'Evaluate...', 'What is the impact of...'",
            "factual": "Generate questions asking for specific facts, dates, numbers, data points"
        }
        
        # Truncate document to avoid token limits
        doc_preview = document[:3000] if len(document) > 3000 else document
        
        prompt = f"""Based on this document, generate {count} diverse questions with the following intent: {intent.upper()}

{intent_instructions.get(intent, '')}

Document content:
{doc_preview}

Requirements:
1. Questions must be DIRECTLY answerable from the document
2. Make questions diverse and cover different topics in the document
3. Questions should be natural and realistic
4. Avoid repetition

Respond with ONLY a JSON array like this:
{{"queries": ["question 1", "question 2", ...]}}

Generate exactly {count} questions."""

        return prompt
    
    def _get_expected_strategies(self, intent: str) -> List[str]:
        """Get expected strategies for an intent"""
        from config import INTENT_STRATEGY_RULES
        
        rules = INTENT_STRATEGY_RULES.get(intent, {})
        return rules.get("primary", ["detailed"])
    
    def _generate_fallback_queries(self, intent: str, count: int) -> List[Dict]:
        """Fallback generic queries if OpenAI fails"""
        
        templates = {
            "definition": [
                "What is the main concept discussed?",
                "Define the key term mentioned.",
                "What does the primary topic mean?"
            ],
            "explanation": [
                "How does the main process work?",
                "Why is this concept important?",
                "Explain the key mechanism."
            ],
            "procedure": [
                "What are the steps involved?",
                "How to implement this?",
                "Guide me through the process."
            ],
            "comparison": [
                "Compare the different approaches mentioned.",
                "What are the differences?",
                "Contrast the main concepts."
            ],
            "analysis": [
                "Analyze the implications.",
                "Evaluate the effectiveness.",
                "What is the impact?"
            ],
            "factual": [
                "What are the specific details?",
                "When did this occur?",
                "What are the exact numbers?"
            ]
        }
        
        template_list = templates.get(intent, ["What is discussed?"])
        
        queries = []
        for i in range(count):
            template = template_list[i % len(template_list)]
            queries.append({
                'query': template,
                'intent': intent,
                'expected_strategies': self._get_expected_strategies(intent)
            })
        
        return queries