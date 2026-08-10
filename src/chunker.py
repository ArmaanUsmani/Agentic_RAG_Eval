# src/chunker.py
import os
import sys
from typing import List, Dict, Any

# Ensure Python can locate the 'src' package
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_experimental.text_splitter import SemanticChunker

try:
    from langchain_huggingface import HuggingFaceEmbeddings
except ImportError:
    from langchain_community.embeddings import HuggingFaceEmbeddings

from src.parser import parse_pdf

print("[INFO] Loading embedding model (all-MiniLM-L6-v2) for Semantic Chunking...")
embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def fixed_chunking(pages: List[Dict[str, Any]], chunk_size: int = 500) -> List[Dict[str, Any]]:
    """Splits page text into fixed-size character blocks with zero overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=0,
        length_function=len
    )
    return _apply_splitter(pages, splitter, "fixed")


def overlap_chunking(pages: List[Dict[str, Any]], chunk_size: int = 500, overlap: int = 100) -> List[Dict[str, Any]]:
    """Splits page text into fixed-size blocks with sliding window overlap."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=overlap,
        length_function=len
    )
    return _apply_splitter(pages, splitter, "overlap")


def semantic_chunking(pages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Splits page text dynamically where sentence-to-sentence semantic similarity shifts."""
    splitter = SemanticChunker(
        embeddings,
        breakpoint_threshold_type="percentile"
    )
    return _apply_splitter(pages, splitter, "semantic")


def _apply_splitter(pages: List[Dict[str, Any]], splitter: Any, strategy_name: str) -> List[Dict[str, Any]]:
    """Helper method to iterate over parsed pages and construct uniform chunk records."""
    all_chunks: List[Dict[str, Any]] = []
    
    for page_data in pages:
        text: str = page_data["content"]
        page_num: int = page_data["page"]
        source: str = page_data["source"]
        
        split_texts = splitter.split_text(text)
        
        for index, chunk_text in enumerate(split_texts):
            all_chunks.append({
                "chunk_id": f"{strategy_name}_p{page_num}_idx{index}",
                "content": chunk_text,
                "page": page_num,
                "source": source,
                "strategy": strategy_name,
                "char_count": len(chunk_text)
            })
            
    return all_chunks


if __name__ == "__main__":
    print("[INFO] Entering main execution block...")
    pdf_path = "data/sample.pdf"
    
    parsed_pages = parse_pdf(pdf_path)
    
    print("\n" + "="*50)
    print("          RUNNING CHUNKING COMPARISON             ")
    print("="*50)
    
    fixed_results = fixed_chunking(parsed_pages)
    overlap_results = overlap_chunking(parsed_pages)
    semantic_results = semantic_chunking(parsed_pages)
    
    print(f"Fixed Chunks Generated:    {len(fixed_results)}")
    print(f"Overlap Chunks Generated:  {len(overlap_results)}")
    print(f"Semantic Chunks Generated: {len(semantic_results)}")
    print("="*50)
    
    if semantic_results:
        print("\n--- SAMPLE SEMANTIC CHUNK INSPECTION ---")
        print(f"Chunk ID:   {semantic_results[0]['chunk_id']}")
        print(f"Page:       {semantic_results[0]['page']}")
        print(f"Length:     {semantic_results[0]['char_count']} chars")
        print(f"Content Preview:\n{semantic_results[0]['content'][:300]}...")
        print("="*50)