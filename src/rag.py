from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from src.reranker import rerank_documents
from src.query_rewriter import build_rewriter, rewrite_query
from src.llm_loader import get_llm                          # ← NEW
from dotenv import load_dotenv
import os

load_dotenv()

PROMPT_TEMPLATE = """You are a helpful assistant analyzing a document.
Answer the question based on the context provided below.
Be specific and extract relevant information from the context.
If the context contains partial information, use it to give the best possible answer.
Only say "I don't know" if the context has absolutely no relevant information.

Context:
{context}

Question: {question}

Provide a clear and detailed answer based on the context above:"""


def format_docs(docs):
    return "\n\n".join(doc.page_content for doc in docs)




def build_rag_chain(vectorstore,model_choice= "gemini"):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 10})
    rewriter = build_rewriter()
    llm = get_llm(model_choice)
    print(f"✅ RAG chain built with {model_choice}!")
    return retriever, rewriter, llm


def ask_question(retriever, question: str,llm, rewriter=None):
    print(f"\n❓ Original Question: {question}")

    search_query = question
    if rewriter:
        search_query = rewrite_query(rewriter, question)

    print("⏳ Retrieving chunks...")
    raw_docs = retriever.invoke(search_query)
    print(f"📥 Retrieved {len(raw_docs)} chunks from FAISS")

    reranked_docs = rerank_documents(search_query, raw_docs, top_k=3)
    context = format_docs(reranked_docs)

    prompt = PromptTemplate(
        template=PROMPT_TEMPLATE,
        input_variables=["context", "question"]
    )

    chain = prompt | llm | StrOutputParser()

    print("\n⏳ Generating answer...")
    answer = chain.invoke({"context": context, "question": question})
    
    if "Provide a clear" in answer:
        answer=answer.split("Provide a clear")[-1]
    if "Question:" in answer:
        answer=answer.split("Question:")[-1]
    answer = answer.strip()

    print(f"\n✅ Answer: {answer}")
    print(f"\n📚 Sources used ({len(reranked_docs)} reranked chunks):")
    for i, doc in enumerate(reranked_docs, 1):
        page = doc.metadata.get("page", "?")
        preview = doc.page_content[:100].replace("\n", " ")
        print(f"   [{i}] Page {page}: {preview}...")

    return answer