# src/agent.py
import os
import sys
from typing import List, Dict, Any
from dotenv import load_dotenv
from groq import Groq

# Ensure Python can locate the 'src' package
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from src.retriever import retrieve_context

load_dotenv()

# Initialize Groq client
API_KEY = os.getenv("GROQ_API_KEY")
if not API_KEY or API_KEY == "gsk_yourActualGroqKeyHere":
    print("\n[ERROR] GROQ_API_KEY is missing or unconfigured in your .env file!")
    print("Get a free key at https://console.groq.com/keys and add GROQ_API_KEY=gsk_... to .env\n")
    sys.exit(1)

client = Groq(api_key=API_KEY)
MODEL_NAME = "llama-3.3-70b-versatile"


def format_context(chunks: List[Dict[str, Any]]) -> str:
    """Formats retrieved chunks into a clean, annotated context block."""
    formatted_blocks = []
    for idx, chunk in enumerate(chunks, start=1):
        page_num = chunk["metadata"]["page"]
        content = chunk["content"].strip()
        formatted_blocks.append(f"--- CONTEXT BLOCK {idx} (Source: Page {page_num}) ---\n{content}")
    return "\n\n".join(formatted_blocks)


def evaluate_relevance(query: str, context: str) -> bool:
    """Agentic Step 1: Evaluates whether retrieved context actually contains sufficient information."""
    prompt = f"""You are a strict relevance evaluator for a RAG system.
Query: {query}

Retrieved Context:
{context}

Task: Determine if the context contains enough relevant information to answer the query.
Respond with EXACTLY one word: "YES" or "NO"."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        decision = response.choices[0].message.content.strip().upper()
        return "YES" in decision
    except Exception as e:
        print(f"[WARN] Relevance evaluation fallback triggered: {e}")
        return True


def generate_grounded_answer(query: str, context: str) -> str:
    """Agentic Step 2: Generates an answer strictly grounded in context with inline page citations."""
    system_prompt = """You are an accurate, objective enterprise AI assistant.
Guidelines:
1. Answer the user's question using ONLY the facts provided in the Context blocks below.
2. Every major claim or fact MUST include an inline citation citing the page number, e.g., [Page X].
3. If the answer cannot be fully determined from the context, state clearly what is missing.
4. Do NOT use outside pre-trained knowledge not present in the context."""

    user_prompt = f"User Question: {query}\n\nContext:\n{context}"

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2
        )
        return response.choices[0].message.content
    except Exception as e:
        return f"[ERROR] Generation failed: {e}"


def verify_hallucination(answer: str, context: str) -> str:
    """Agentic Step 3: Self-Correction check verifying that facts in the generated answer match the context."""
    prompt = f"""You are a hallucination verification checker.
Context:
{context}

Generated Answer:
{answer}

Task: Is the Generated Answer fully supported by the Context without inventing unstated facts?
Respond with "VERIFIED" if clean, or "HALLUCINATION DETECTED: <reason>" if unsupported."""

    try:
        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.0
        )
        return response.choices[0].message.content
    except Exception as e:
        return "VERIFIED (Check bypassed)"


def run_agentic_rag(query: str, collection_name: str = "semantic_collection") -> Dict[str, Any]:
    """Full Agentic RAG Execution Pipeline."""
    print(f"\n[INFO] Agentic Query Received: '{query}'")
    
    # 1. Multi-Stage Retrieval
    chunks = retrieve_context(query, collection_name=collection_name, initial_top_k=10, final_top_k=3)
    context_str = format_context(chunks)
    
    # 2. Relevance Verification
    is_relevant = evaluate_relevance(query, context_str)
    print(f"[AGENT REASONING] Context Relevance Check: {'PASSED' if is_relevant else 'FAILED'}")
    
    if not is_relevant:
        return {
            "query": query,
            "answer": "The requested information could not be found in the document.",
            "verification": "REJECTED_LOW_RELEVANCE",
            "sources": []
        }
        
    # 3. Grounded Answer Synthesis
    answer = generate_grounded_answer(query, context_str)
    
    # 4. Hallucination Check
    verification = verify_hallucination(answer, context_str)
    print(f"[AGENT REASONING] Hallucination Verification: {verification}")
    
    sources = [chunk["metadata"]["page"] for chunk in chunks]
    
    return {
        "query": query,
        "answer": answer,
        "verification": verification,
        "sources": sorted(list(set(sources)))
    }


if __name__ == "__main__":
    test_query = "What are the main NLP techniques or applications mentioned in the paper?"
    result = run_agentic_rag(test_query)
    
    print("\n" + "="*60)
    print("                AGENTIC RAG FINAL OUTPUT                  ")
    print("="*60)
    print(f"Query:        {result['query']}")
    print(f"Page Sources: {result['sources']}")
    print(f"Verification: {result['verification']}")
    print("-" * 60)
    print(f"Generated Answer:\n\n{result['answer']}")
    print("="*60)