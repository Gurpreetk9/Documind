
def get_retriever(vectorstore,k=3):
    
    retriever = vectorstore.as_retriever(
        search_kwargs={"k": k},
        search_type="similarity",
    )
    
    return retriever

def retrieve_and_show(vectorstore,query: str,k=3):
    
    retriever = get_retriever(vectorstore,k)
    
    docs = retriever.invoke(query)
    
    print(f"\n🔍 Query: '{query}'")
    print(f"📄 Retrieved {len(docs)} chunks:\n")
    
    for i, doc in enumerate(docs, 1):
        print(f"── Chunk {i} ──────────────────────")
        print(f"Source: {doc.metadata.get('source', 'unknown')}")
        print(f"Page:   {doc.metadata.get('page', '?')}")
        print(f"Text:   {doc.page_content[:300]}...")
        print()
    
    return docs