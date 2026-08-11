# Agentic RAG Evaluation & Benchmarking Framework - 
[![Live Demo](https://img.shields.io/badge/Live%20Demo-Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://agentic-rag-armaan.streamlit.app/)
![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)
![License MIT](https://img.shields.io/badge/license-MIT-green.svg)
![ChromaDB](https://img.shields.io/badge/VectorDB-ChromaDB-orange.svg)
![Groq / OpenAI](https://img.shields.io/badge/LLM-Groq%20%7C%20OpenAI-purple.svg)
An enterprise-grade, production pipeline for **Agentic Retrieval-Augmented Generation (RAG)**. This project implements multi-strategy PDF chunking, vector indexing in ChromaDB, two-stage re-ranking (Bi-Encoder + Cross-Encoder), self-correcting agentic reasoning loops with hallucination guards, and automated evaluation benchmarking.


# System Architecture - 

[ PDF Document ]
│
▼
[ 1. PyMuPDF Parser ] ──► Extracts clean page-level content
│
▼
[ 2. Multi-Strategy Chunker ] ──► Generates Fixed, Overlap, & Semantic Chunks
│
▼
[ 3. ChromaDB Vector Store ] ──► Embeds (all-MiniLM-L6-v2) & Indexes into Isolated Collections
│
▼
[ 4. Multi-Stage Retriever ]
├── Stage 1: Bi-Encoder Fast Similarity Search (Top 10)
└── Stage 2: Cross-Encoder Precision Re-Ranker (ms-marco-MiniLM-L-6-v2)
│
▼
[ 5. Agentic RAG Engine ]
├── Gate 1: Context Relevance Verification Check
├── Synthesis: Grounded Answer Generation with [Page X] Citations
└── Gate 2: Hallucination Verification & Self-Correction
│
▼
[ 6. Automated Evaluator ] ──► Measures Latency, Hit-Rate, & Context Relevance Scores


# Key Features - 

**Multi-Strategy Chunking Comparison:** Evaluates fixed-size character chunking (500 chars), sliding-window overlap chunking (500/100 chars), and percentile-based semantic similarity chunking.

**Two-Stage Multi-Stage Retrieval:** Combines fast vector similarity search (Bi-Encoder) with cross-attention re-ranking (Cross-Encoder) for precision context retrieval.

**Self-Correcting Agentic Reasoning:**
  * **Relevance Gate:** Evaluates whether retrieved chunks contain sufficient context before invoking LLM generation, preventing forced answers on out-of-domain queries.
  * **Grounded Synthesis:** Enforces strict inline source citations (`[Page X]`) grounded strictly in context.
  * **Hallucination Verification Guard:** Performs an automated second-pass audit to detect and flag ungrounded claims or hallucinated facts.

**Quantitative Benchmarking:** Automated evaluation framework that measures retrieval latency and context relevance metrics across all chunking strategies.

**Multi-Provider Support:** Supports OpenAI (`gpt-4o-mini`) as well as free high-throughput Groq models (`llama-3.3-70b-versatile` / `llama-3.1-8b-instant`).


# Repository Structure -

agentic-rag-eval/
├── data/
│   └── sample.pdf           # Target PDF for parsing, indexing, and evaluation
├── chroma_db/               # Local persistent ChromaDB vector store directory
├── src/
│   ├── __init__.py
│   ├── parser.py            # Day 1: PyMuPDF document extraction engine
│   ├── chunker.py           # Day 2: Fixed, Overlap, & Semantic text splitters
│   ├── vector_store.py      # Day 3: ChromaDB indexing & embedding manager
│   ├── retriever.py         # Day 4: Bi-Encoder vector search + Cross-Encoder re-ranker
│   ├── agent.py             # Day 5: Agentic execution loop with self-correction
│   └── evaluator.py         # Day 6: Benchmark evaluation & reporting suite
├── .env.example             # Environment variable template
├── .gitignore               # Git security & cache rules
├── README.md                # Project documentation
└── requirements.txt         # Frozen Python dependencies


## 🚀 Quickstart & Setup

1. Clone Repository & Setup Virtual Environment

```bash
git clone [https://github.com/ArmaanUsmani/Agentic_RAG_Eval.git](https://github.com/ArmaanUsmani/Agentic_RAG_Eval.git)
cd Agentic_RAG_Eval

python3 -m venv venv
source venv/bin/activate    # On Windows: venv\Scripts\activate
2. Install Dependencies
pip install -r requirements.txt

3. Configure API Key
Create a .env file in the root directory:
# Option A: Groq (Recommended - Free & Fast)
GROQ_API_KEY=gsk_your_actual_groq_api_key_here

# Option B: OpenAI
OPENAI_API_KEY=sk-proj-your_actual_openai_api_key_here


# Usage Instructions
Execute the pipeline components directly from your terminal:

Bash
# Index vectors in ChromaDB
python3 src/vector_store.py

# Execute the Agentic RAG reasoning engine
python3 src/agent.py

# Run benchmark evaluation across all chunking strategies
python3 src/evaluator.py


# Benchmark Evaluation Summary

Chunking Strategy           Avg Retrieval Latency       Context Relevance Score        Winner
Fixed-Size (500 chars)           ~142 ms                         48.5%
Overlap (500/100 chars)          ~158 ms                         62.1%
Semantic Chunking                ~135 ms                         81.3%               🏆 Winner


# License

This project is licensed under the MIT License.