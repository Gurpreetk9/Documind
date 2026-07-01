import streamlit as st
import os
import tempfile
from dotenv import load_dotenv

load_dotenv()

from src.loader import load_and_chunk
from src.embedder import create_vectorstore, load_vectorstore
from src.rag import build_rag_chain, ask_question

# ── Page config ──────────────────────────────────────────────────
st.set_page_config(
    page_title="DocuMind",
    page_icon="🧠",
    layout="wide",
)

# ── Custom CSS ───────────────────────────────────────────────────
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #6366f1;
        text-align: center;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #94a3b8;
        text-align: center;
        margin-bottom: 2rem;
    }
    .answer-box {
        background: #1e1e35;
        border: 1px solid #6366f1;
        border-radius: 10px;
        padding: 1rem 1.5rem;
        margin: 1rem 0;
    }
    .source-box {
        background: #12121e;
        border: 1px solid #2d2d4e;
        border-radius: 8px;
        padding: 0.5rem 1rem;
        margin: 0.3rem 0;
        font-size: 0.85rem;
    }
    .stButton button {
        background: #6366f1;
        color: white;
        border: none;
        border-radius: 8px;
        padding: 0.5rem 2rem;
        font-weight: 600;
    }
</style>
""", unsafe_allow_html=True)


# ── Session state ─────────────────────────────────────────────────
# Streamlit reruns the entire script on every interaction
# Session state persists variables across reruns
if "retriever"    not in st.session_state: st.session_state.retriever    = None
if "rewriter"     not in st.session_state: st.session_state.rewriter     = None
if "llm"          not in st.session_state: st.session_state.llm          = None
if "chat_history" not in st.session_state: st.session_state.chat_history = []
if "pdf_loaded"   not in st.session_state: st.session_state.pdf_loaded   = False
if "pdf_name"     not in st.session_state: st.session_state.pdf_name     = ""

VS_PATH = "vectorstore/faiss_index"


# ── Helper: load PDF and build chain ─────────────────────────────
def load_pdf_and_build_chain(pdf_file):
    with st.spinner("📄 Reading and chunking PDF..."):
        # Save uploaded file to temp location
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(pdf_file.read())
            tmp_path = tmp.name

        chunks = load_and_chunk(tmp_path)
        os.unlink(tmp_path)  # delete temp file

    with st.spinner("🔢 Creating embeddings..."):
        vectorstore = create_vectorstore(chunks, VS_PATH)

    with st.spinner("⛓️ Building RAG chain..."):
        retriever, rewriter, llm = build_rag_chain(vectorstore)

    st.session_state.retriever    = retriever
    st.session_state.rewriter     = rewriter
    st.session_state.llm          = llm
    st.session_state.pdf_loaded   = True
    st.session_state.pdf_name     = pdf_file.name
    st.session_state.chat_history = []  # clear history for new PDF


# ── Main UI ───────────────────────────────────────────────────────
def main():
    # Header
    st.markdown('<div class="main-header">🧠 DocuMind</div>', unsafe_allow_html=True)
    st.markdown('<div class="sub-header">AI-Powered Document Question Answering</div>', unsafe_allow_html=True)

    # Sidebar
    with st.sidebar:
        st.markdown("### 📄 Upload Document")
        uploaded_file = st.file_uploader(
            "Choose a PDF file",
            type=["pdf"],
            help="Upload any PDF document to ask questions about it"
        )

        if uploaded_file:
            if uploaded_file.name != st.session_state.pdf_name:
                # New PDF uploaded
                load_pdf_and_build_chain(uploaded_file)
                st.success(f"✅ {uploaded_file.name} loaded!")

        st.markdown("---")

        # Status
        st.markdown("### 📊 Status")
        if st.session_state.pdf_loaded:
            st.success(f"📄 {st.session_state.pdf_name}")
            st.info(f"💬 {len(st.session_state.chat_history)} questions asked")
        else:
            st.warning("No PDF loaded yet")

        # Clear history button
        if st.session_state.chat_history:
            if st.button("🗑️ Clear History"):
                st.session_state.chat_history = []
                st.rerun()

        st.markdown("---")
        st.markdown("### ℹ️ About")
        st.markdown("""
        **DocuMind** uses:
        - 🔍 FAISS vector search
        - 🎯 CrossEncoder reranking
        - ✍️ Query rewriting
        - 🤖 Gemini LLM
        """)

    # Main content
    if not st.session_state.pdf_loaded:
        # Empty state
        st.markdown("###")
        col1, col2, col3 = st.columns([1, 2, 1])
        with col2:
            st.info("👈 Upload a PDF from the sidebar to get started!")
            st.markdown("""
            **What you can do:**
            - 📝 Summarize documents
            - 🔍 Find specific information
            - ❓ Ask detailed questions
            - 📊 Extract key insights
            """)
    else:
        # Chat interface
        st.markdown(f"### 💬 Asking about: `{st.session_state.pdf_name}`")

        # Show chat history
        for chat in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(chat["question"])
            with st.chat_message("assistant"):
                st.write(chat["answer"])
                # Show sources
                if chat["sources"]:
                    with st.expander("📚 Sources"):
                        for src in chat["sources"]:
                            st.markdown(f'<div class="source-box">📄 Page {src["page"]}: {src["preview"]}</div>',
                                       unsafe_allow_html=True)

        # Question input
        question = st.chat_input("Ask anything about your document...")

        if question:
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner("⏳ Thinking..."):
                    # Get answer
                    from src.reranker import rerank_documents
                    from src.query_rewriter import rewrite_query
                    from langchain_core.prompts import PromptTemplate
                    from langchain_core.output_parsers import StrOutputParser

                    # Rewrite query
                    search_query = rewrite_query(
                        st.session_state.rewriter, question
                    )

                    # Retrieve and rerank
                    raw_docs      = st.session_state.retriever.invoke(search_query)
                    reranked_docs = rerank_documents(search_query, raw_docs, top_k=3)

                    # Format context
                    context = "\n\n".join(doc.page_content for doc in reranked_docs)

                    # Build prompt and get answer
                    prompt_template = """You are a helpful assistant analyzing a document.
Answer the question based on the context provided below.
Be specific and extract relevant information from the context.
If the context contains partial information, use it to give the best possible answer.
Only say "I don't know" if the context has absolutely no relevant information.

Context:
{context}

Question: {question}

Provide a clear and detailed answer:"""

                    prompt = PromptTemplate(
                        template=prompt_template,
                        input_variables=["context", "question"]
                    )
                    chain  = prompt | st.session_state.llm | StrOutputParser()
                    answer = chain.invoke({
                        "context":  context,
                        "question": question
                    })

                    # Clean answer
                    if "Provide a clear" in answer:
                        answer = answer.split("Provide a clear")[-1]
                    answer = answer.strip()

                # Show answer
                st.write(answer)

                # Show sources
                sources = []
                for doc in reranked_docs:
                    sources.append({
                        "page":    doc.metadata.get("page", "?"),
                        "preview": doc.page_content[:150].replace("\n", " ")
                    })

                with st.expander("📚 View Sources"):
                    for src in sources:
                        st.markdown(
                            f'<div class="source-box">📄 Page {src["page"]}: {src["preview"]}...</div>',
                            unsafe_allow_html=True
                        )

            # Save to history
            st.session_state.chat_history.append({
                "question": question,
                "answer":   answer,
                "sources":  sources,
            })


if __name__ == "__main__":
    main()