import streamlit as st
import os
import time
import subprocess
import sys

# Import your main RAG function. 
# Ensure this matches the exact function name in your src/agent.py
from src.agent import run_agentic_rag 

# --- PAGE CONFIGURATION ---
st.set_page_config(page_title="Agentic RAG Pipeline", page_icon="🤖", layout="wide")
st.title("🤖 Agentic RAG Evaluation Platform")
st.markdown("Upload a PDF to index it using multi-strategy chunking, then chat with the document using self-correcting agentic reasoning.")

# --- INITIALIZE SESSION STATE ---
if "messages" not in st.session_state:
    st.session_state.messages = []
if "pdf_indexed" not in st.session_state:
    st.session_state.pdf_indexed = False

# --- SIDEBAR: UPLOAD & INDEXING ---
with st.sidebar:
    st.header("📄 Document Management")
    uploaded_file = st.file_uploader("Upload a PDF document", type="pdf")
    
    if uploaded_file is not None:
        if st.button("🚀 Process & Index Document"):
            with st.spinner("Indexing document... This may take a moment."):
                # 1. Save uploaded file to the data folder
                os.makedirs("data", exist_ok=True)
                file_path = os.path.join("data", "sample.pdf")
                with open(file_path, "wb") as f:
                    f.write(uploaded_file.getbuffer())
                
                # 2. Run your existing pipeline scripts sequentially
                try:
                    subprocess.run([sys.executable, "src/vector_store.py"], check=True)
                    st.session_state.pdf_indexed = True
                    st.success("✅ Document parsed, chunked, and indexed successfully!")
                except subprocess.CalledProcessError:
                    st.error("❌ Error during indexing. Check your terminal logs.")

    st.divider()
    st.markdown("### ⚙️ Pipeline Status")
    if st.session_state.pdf_indexed:
        st.success("🟢 Vector Database Ready")
    else:
        st.warning("🟡 Awaiting Document Upload")

# --- MAIN CHAT INTERFACE ---
# Display previous chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask a question about the uploaded document..."):
    if not st.session_state.pdf_indexed:
        st.error("Please upload and process a PDF document first!")
    else:
        # 1. Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.messages.append({"role": "user", "content": prompt})

        # 2. Run Agentic RAG and display assistant response
        with st.chat_message("assistant"):
            with st.spinner("Agent is analyzing context and verifying facts..."):
                start_time = time.time()
                
                # Call your backend agent function
                result = run_agentic_rag(prompt)
                
                latency = round(time.time() - start_time, 2)
                answer = result.get("answer", "No answer generated.")
                verification = result.get("verification", "No guardrail data.")
                sources = result.get("sources", [])

                # Display the final answer
                st.markdown(answer)
                
                # Display the "Behind the Scenes" Agentic Metrics
                with st.expander("🛠️ Agentic Verification Logs (Under the Hood)"):
                    st.markdown(f"**⏱️ Total Latency:** {latency} seconds")
                    st.markdown(f"**🛡️ Guardrail Status:**\n{verification}")
                    st.markdown(f"**📑 Page Sources:** {sources}")

        # 3. Save assistant message to history
        st.session_state.messages.append({"role": "assistant", "content": answer})