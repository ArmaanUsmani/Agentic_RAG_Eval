# src/vector_store.py
import os
import sys
import chromadb
from typing import List, Dict, Any

# Ensure Python can locate the 'src' package
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

from src.parser import parse_pdf
from src.chunker import fixed_chunking, overlap_chunking, semantic_chunking

# Local persistence directory for ChromaDB storage
DB_DIR = "chroma_db"


def get_chroma_client() -> chromadb.PersistentClient: # type: ignore
    """Returns a persistent ChromaDB client saved to the local disk."""
    return chromadb.PersistentClient(path=DB_DIR)


def index_chunks(collection_name: str, chunks: List[Dict[str, Any]], embedding_model: Any) -> chromadb.Collection:
    """
    Embeds chunk text contents and indexes them into a named ChromaDB collection.
    """
    client = get_chroma_client()
    
    # Reset collection if it already exists to prevent duplicate indexing
    try:
        client.delete_collection(name=collection_name)
    except Exception:
        pass
        
    collection = client.create_collection(
        name=collection_name,
        metadata={"hnsw:space": "cosine"}  # Use Cosine distance for similarity search
    )
    
    print(f"[INFO] Generating embeddings & indexing {len(chunks)} chunks into '{collection_name}'...")
    
    # Extract metadata fields for ChromaDB
    ids = [chunk["chunk_id"] for chunk in chunks]
    documents = [chunk["content"] for chunk in chunks]
    metadatas = [
        {
            "page": chunk["page"],
            "source": chunk["source"],
            "strategy": chunk["strategy"],
            "char_count": chunk["char_count"]
        }
        for chunk in chunks
    ]
    
    # Generate dense 384-dimensional vector embeddings
    embeddings = embedding_model.embed_documents(documents)
    
    # Insert vectors, original text documents, and page metadata into database
    collection.add(
        ids=ids,
        embeddings=embeddings,
        documents=documents,
        metadatas=metadatas
    )
    
    print(f"[SUCCESS] Successfully indexed {collection.count()} vectors into '{collection_name}'.")
    return collection


if __name__ == "__main__":
    print("[INFO] Starting Day 3: ChromaDB Vector Indexing...")
    
    # 1. Parse PDF
    pages = parse_pdf("data/sample.pdf")
    
    # 2. Generate chunks for all 3 strategies
    fixed_chunks = fixed_chunking(pages)
    overlap_chunks = overlap_chunking(pages)
    semantic_chunks = semantic_chunking(pages)
    
    # 3. Load Hugging Face Embedding Model
    print("\n[INFO] Loading Embedding Model (sentence-transformers/all-MiniLM-L6-v2)...")
    embed_fn = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    
    # 4. Index chunks into 3 isolated ChromaDB collections
    print("\n" + "="*50)
    print("          INDEXING CHUNKS INTO CHROMADB           ")
    print("="*50)
    
    index_chunks("fixed_collection", fixed_chunks, embed_fn)
    index_chunks("overlap_collection", overlap_chunks, embed_fn)
    index_chunks("semantic_collection", semantic_chunks, embed_fn)
    
    print("="*50)
    print("[COMPLETE] All 3 collection indexes saved to directory: ./chroma_db/")