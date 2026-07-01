from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings

def create_vectorstore(chunks,save_path="vectorstore/faiss_index"): 
    
    
    print("⏳ Loading embedding model (downloads ~80MB first time)...")

    embeddings = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs = {"device": "cpu"}
    )
    
    print("✅ Embedding model loaded!")
    print(f"⏳ Embedding {len(chunks)} chunks... (may take 1-2 minutes)")
    
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(save_path)
    
    print(f"✅ Vectorstore saved to {save_path}")
    print(f"   Stored {vectorstore.index.ntotal} vectors")
    
    return vectorstore

def load_vectorstore(save_path="vectorstore/faiss_index"): 
    
    embeddings = HuggingFaceEmbeddings(
        model_name = "sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs = {"device": "cpu"}
    )
    
    vectorstore = FAISS.load_local(
        folder_path = save_path,
        embeddings = embeddings,
        allow_dangerous_deserialization = True
    )
    
    print(f"✅ Vectorstore loaded from '{save_path}'")
    print(f"   Contains {vectorstore.index.ntotal} vectors")
    
    return vectorstore