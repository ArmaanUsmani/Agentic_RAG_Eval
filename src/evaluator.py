# src/evaluator.py
import os
import sys
import time
from typing import List, Dict, Any

# Ensure Python can locate the 'src' package
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.retriever import retrieve_context

# Benchmark Test Suite: Ground Truth Queries & Expected Page Targets
EVAL_DATASET = [
    {
        "query": "What are the main NLP techniques or applications mentioned in the paper?",
        "keywords": ["extraction", "classification", "matching", "NER", "LLM", "generation"],
    },
    {
        "query": "How are job matching and skill extraction handled in HR systems?",
        "keywords": ["matching", "skill", "extraction", "job", "candidate", "resume"],
    },
    {
        "query": "What are the key conclusions or future research directions discussed in section 5?",
        "keywords": ["conclusion", "summary", "future", "research", "fairness", "accuracy"],
    }
]

STRATEGIES = ["fixed_collection", "overlap_collection", "semantic_collection"]


def calculate_relevance_score(chunks: List[Dict[str, Any]], keywords: List[str]) -> float:
    """Calculates a heuristic relevance score based on keyword hit density across chunks."""
    if not chunks:
        return 0.0
        
    total_score = 0.0
    for chunk in chunks:
        text = chunk["content"].lower()
        hits = sum(1 for kw in keywords if kw.lower() in text)
        total_score += (hits / len(keywords))
        
    return round((total_score / len(chunks)) * 100, 2)


def evaluate_strategy(strategy_name: str) -> Dict[str, Any]:
    """Evaluates retrieval latency and context quality for a given ChromaDB collection."""
    total_time_ms = 0.0
    relevance_scores = []
    
    for item in EVAL_DATASET:
        query = item["query"]
        keywords = item["keywords"]
        
        start_time = time.time()
        chunks = retrieve_context(query, collection_name=strategy_name, initial_top_k=10, final_top_k=3)
        elapsed_ms = (time.time() - start_time) * 1000
        
        total_time_ms += elapsed_ms
        score = calculate_relevance_score(chunks, keywords)
        relevance_scores.append(score)
        
    avg_latency = round(total_time_ms / len(EVAL_DATASET), 2)
    avg_relevance = round(sum(relevance_scores) / len(relevance_scores), 2)
    
    return {
        "strategy": strategy_name.replace("_collection", "").capitalize(),
        "avg_latency_ms": avg_latency,
        "relevance_score": avg_relevance
    }


def run_benchmark():
    """Runs evaluation benchmark across all 3 chunking strategies."""
    print("\n" + "="*65)
    print("          STARTING RAG SYSTEM BENCHMARK & EVALUATION          ")
    print("="*65)
    
    results = []
    for strategy in STRATEGIES:
        print(f"[EVALUATING] Strategy: '{strategy}'...")
        metrics = evaluate_strategy(strategy)
        results.append(metrics)
        
    print("\n" + "="*65)
    print("                   FINAL EVALUATION REPORT                    ")
    print("="*65)
    print(f"| {'Strategy':<12} | {'Avg Latency (ms)':<18} | {'Context Relevance':<18} |")
    print("|" + "-"*14 + "|" + "-"*20 + "|" + "-"*20 + "|")
    
    for res in results:
        print(f"| {res['strategy']:<12} | {res['avg_latency_ms']:<18.2f} | {res['relevance_score']:<17}% |")
        
    print("="*65)
    
    # Identify Winner
    winner = max(results, key=lambda x: x["relevance_score"])
    print(f"\n🏆 [WINNING STRATEGY]: {winner['strategy']} Chunking (Relevance Score: {winner['relevance_score']}%)")


if __name__ == "__main__":
    run_benchmark()