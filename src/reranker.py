from sentence_transformers import CrossEncoder
from langchain_core.documents import Document

reranker_model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")

def rerank_documents(query:str,docs:list,top_k:int = 3) -> list:
    if not docs:
        return docs
    
    pairs = [(query, doc.page_content) for doc in docs]
    
    scores = reranker_model.predict(pairs)
    
    scored_docs = list(zip(scores, docs))
    
    scored_docs.sort(key=lambda x: x[0], reverse=True)
    
    print(f"\n📊 Reranking scores (higher = more relevant):")
    for score, doc in scored_docs:
        preview = doc.page_content[:60].replace("\n", " ")
        print(f"   {score:.3f} → {preview}...")

    top_docs = [doc for _, doc in scored_docs[:top_k]]
    
    return top_docs