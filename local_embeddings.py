# local_embeddings.py
"""Local embeddings using Sentence Transformers"""

from sentence_transformers import SentenceTransformer
import numpy as np
from typing import List, Union
from config import SENTENCE_TRANSFORMER_MODEL


class LocalEmbeddings:
    """Local embedding generation using Sentence Transformers"""
    
    def __init__(self, model_name: str = SENTENCE_TRANSFORMER_MODEL):
        print(f"Loading local embedding model: {model_name}...")
        self.model = SentenceTransformer(model_name)
        print(f"✅ Model loaded successfully")
    
    def embed_query(self, text: str) -> List[float]:
        """Embed a single query"""
        embedding = self.model.encode(text, convert_to_numpy=True)
        return embedding.tolist()
    
    
    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """Embed multiple documents"""
        embeddings = self.model.encode(texts, convert_to_numpy=True, show_progress_bar=True)
        return embeddings.tolist()
    
    def get_embedding_dimension(self) -> int:
        """Get embedding dimension"""
        return self.model.get_sentence_embedding_dimension()