# src/retriever.py
import os
import sys
from typing import List, Dict, Any
import chromadb
from sentence_transformers import CrossEncoder

# Ensure Python can locate the 'src' package
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

from src.vector_store import DB_DIR

# Initialize cross-encoder reranker model
print("[INFO] Loading Cross-Encoder Re-Ranker (ms-marco-MiniLM-L-6-v2)...")
reranker = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def vector_search(query: str, collection_name: str = "semantic_collection", top_k: int = 10) -> List[Dict[str, Any]]:
    """
    Stage 1: Performs initial cosine similarity search against ChromaDB.
    Returns top_k matching chunks.
    """
    client = chromadb.PersistentClient(path=DB_DIR)
    collection = client.get_collection(name=collection_name)
    
    # Load embedding model to vectorize query
    embed_fn = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    query_vector = embed_fn.embed_query(query)
    
    # Query ChromaDB
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=top_k,
        include=["documents", "metadatas", "distances"]
    )
    
    candidates = []
    if results and results["documents"]:
        docs = results["documents"][0]
        metas = results["metadatas"][0] # type: ignore
        ids = results["ids"][0]
        distances = results["distances"][0] # type: ignore
        
        for doc, meta, cid, dist in zip(docs, metas, ids, distances):
            candidates.append({
                "chunk_id": cid,
                "content": doc,
                "metadata": meta,
                "distance": dist
            })
            
    return candidates


def rerank_chunks(query: str, chunks: List[Dict[str, Any]], top_k: int = 3) -> List[Dict[str, Any]]:
    """
    Stage 2: Re-ranks candidate chunks using the Cross-Encoder model.
    """
    if not chunks:
        return []
        
    # Create (Query, Chunk_Text) pairs for Cross-Encoder evaluation
    pairs = [[query, chunk["content"]] for chunk in chunks]
    
    # Calculate cross-encoder relevance scores
    scores = reranker.predict(pairs)
    
    # Attach relevance scores to chunk records
    for idx, score in enumerate(scores):
        chunks[idx]["rerank_score"] = float(score)
        
    # Sort chunks descending by rerank score
    reranked_chunks = sorted(chunks, key=lambda x: x["rerank_score"], reverse=True)
    
    return reranked_chunks[:top_k]


def retrieve_context(query: str, collection_name: str = "semantic_collection", initial_top_k: int = 10, final_top_k: int = 3) -> List[Dict[str, Any]]:
    """
    Full Retrieval Pipeline: Stage 1 Vector Search -> Stage 2 Cross-Encoder Re-ranking.
    """
    # Step 1: Broad Vector Search
    initial_candidates = vector_search(query, collection_name=collection_name, top_k=initial_top_k)
    
    # Step 2: Precision Cross-Encoder Re-ranking
    final_chunks = rerank_chunks(query, initial_candidates, top_k=final_top_k)
    
    return final_chunks


if __name__ == "__main__":
    # --- TEST EXECUTION FOR DAY 4 ---
    test_query = "What are the key methodologies or conclusions discussed in this document?"
    
    print("\n" + "="*60)
    print("          TESTING MULTI-STAGE RETRIEVAL ENGINE            ")
    print("="*60)
    print(f"Query: '{test_query}'\n")
    
    # Retrieve context from semantic_collection
    retrieved_results = retrieve_context(
        query=test_query,
        collection_name="semantic_collection",
        initial_top_k=10,
        final_top_k=3
    )
    
    print(f"[SUCCESS] Retrieved Top {len(retrieved_results)} Re-Ranked Chunks:\n")
    
    for rank, chunk in enumerate(retrieved_results, start=1):
        print(f"--- RANK #{rank} (Re-Rank Score: {chunk['rerank_score']:.4f}) ---")
        print(f"Chunk ID:  {chunk['chunk_id']}")
        print(f"Page:      {chunk['metadata']['page']}")
        print(f"Content:   {chunk['content'][:250]}...\n")
    print("="*60)