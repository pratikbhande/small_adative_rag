# vector_store_local.py
"""Local vector store with ChromaDB"""

import chromadb
from chromadb.config import Settings
from typing import List, Dict
import os
from local_embeddings import LocalEmbeddings


class LocalVectorStore:
    """Local vector store using ChromaDB"""
    
    def __init__(self, user_id: str):
        self.user_id = user_id
        self.embeddings = LocalEmbeddings()
        
        # Create directory
        os.makedirs("./chroma_db_local", exist_ok=True)
        
        # Initialize ChromaDB client
        self.client = chromadb.PersistentClient(path="./chroma_db_local")
        
        # Collection name
        self.collection_name = f"docs_{user_id}_local"
        
        # Get or create collection
        try:
            self.collection = self.client.get_collection(name=self.collection_name)
            print(f"✅ Loaded existing collection: {self.collection_name}")
        except:
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print(f"✅ Created new collection: {self.collection_name}")
    
    def add_documents(self, texts: List[str]) -> None:
        """Add document chunks to vector store"""
        if not texts:
            return
        
        try:
            print(f"Generating embeddings for {len(texts)} documents...")
            embeddings = self.embeddings.embed_documents(texts)
            
            # Prepare data
            ids = [f"doc_{self.user_id}_{i}_{hash(text)}" for i, text in enumerate(texts)]
            metadatas = [{"chunk_id": i, "user_id": self.user_id, "text_length": len(text)} 
                        for i, text in enumerate(texts)]
            
            # Add to collection
            self.collection.add(
                embeddings=embeddings,
                documents=texts,
                metadatas=metadatas,
                ids=ids
            )
            print(f"✅ Added {len(texts)} documents to vector store")
        except Exception as e:
            print(f"Error adding documents: {str(e)}")
            raise
    
    def search(self, query: str, top_k: int = 3) -> List[Dict]:
        """Search for relevant documents"""
        try:
            # Generate query embedding
            query_embedding = self.embeddings.embed_query(query)
            
            # Search
            results = self.collection.query(
                query_embeddings=[query_embedding],
                n_results=top_k
            )
            
            # Format results
            retrieved_docs = []
            if results['documents'] and results['documents'][0]:
                for i, doc in enumerate(results['documents'][0]):
                    retrieved_docs.append({
                        'content': doc,
                        'id': results['ids'][0][i],
                        'distance': results['distances'][0][i] if 'distances' in results else 0.0,
                        'metadata': results['metadatas'][0][i] if 'metadatas' in results else {}
                    })
            
            return retrieved_docs
        except Exception as e:
            print(f"Error searching documents: {str(e)}")
            return []
    
    def clear_collection(self) -> None:
        """Clear all documents"""
        try:
            self.client.delete_collection(name=self.collection_name)
            self.collection = self.client.create_collection(
                name=self.collection_name,
                metadata={"hnsw:space": "cosine"}
            )
            print("✅ Collection cleared")
        except Exception as e:
            print(f"Error clearing collection: {str(e)}")
    
    def get_collection_stats(self) -> Dict:
        """Get collection statistics"""
        try:
            count = self.collection.count()
            return {
                'document_count': count,
                'collection_name': self.collection_name
            }
        except:
            return {
                'document_count': 0,
                'collection_name': self.collection_name
            }
