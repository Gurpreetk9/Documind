from dotenv import load_dotenv
load_dotenv()

from src.loader import load_and_chunk
from src.embedder import create_vectorstore, load_vectorstore
from src.rag import build_rag_chain, ask_question
import os

PDF_PATH = "data/Research_paper.pdf"
VS_PATH  = "vectorstore/faiss_index"


def main():
    print("=" * 50)
    print("       DocuMind — AI Document Assistant")
    print("=" * 50)

    print("\nChoose your LLM:")
    print("1. Gemini API       (fast, cloud)")
    print("2. Fine-tuned Phi-2 (local, slower but domain-specific)")
    choice = input("\nEnter 1 or 2: ").strip()
    model_choice = "finetuned" if choice == "2" else "gemini"
    print(f"\n✅ Using: {model_choice}")
    
    
    print("\n📂 Loading vectorstore...")
    if os.path.exists(VS_PATH):
        vectorstore = load_vectorstore(VS_PATH)
    else:
        print("⚠️  No vectorstore found, creating from scratch...")
        chunks = load_and_chunk(PDF_PATH)
        vectorstore = create_vectorstore(chunks, VS_PATH)
    print("✅ Ready!")

    print("\n⛓️  Building RAG chain...")
    retriever, rewriter,llm = build_rag_chain(vectorstore,model_choice)

    print("\n" + "=" * 55)
    print("  Ask anything about your document!")
    print("  Type 'quit'   → exit")
    print("  Type 'switch' → swap between Gemini and fine-tuned")
    print("  Type 'new'    → load different PDF")
    print("=" * 55)

    while True:
        user_input = input("\n🙋 Your question: ").strip()

        if not user_input:
            continue

        if user_input.lower() in ["quit", "exit", "q"]:
            print("\n👋 Goodbye!")
            break
        
        if user_input.lower() == "switch":
            model_choice = "finetuned" if model_choice == "gemini" else "gemini"
            print(f"\n🔄 Switching to: {model_choice}...")
            retriever, rewriter, llm = build_rag_chain(vectorstore, model_choice)
            print(f"✅ Now using: {model_choice}")
            continue
        
        if user_input.lower() == "new":
            new_pdf = input("📄 Enter PDF path (e.g. data/myfile.pdf): ").strip()
            if not os.path.exists(new_pdf):
                print(f"❌ File not found: {new_pdf}")
                continue
            print("⏳ Loading new PDF...")
            chunks = load_and_chunk(new_pdf)
            vectorstore = create_vectorstore(chunks, VS_PATH)
            retriever, rewriter, llm = build_rag_chain(vectorstore,model_choice)
            print("✅ New PDF loaded! Ask your questions.")
            continue

        ask_question(retriever, user_input,llm, rewriter)


if __name__ == "__main__":
    main()