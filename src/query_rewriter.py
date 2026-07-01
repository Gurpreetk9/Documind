from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv
import os

load_dotenv()

def build_rewriter():
    
    prompt = PromptTemplate(
        template="""You are an expert at rewriting search queries to be more specific and searchable.
Rewrite the following question to be more detailed and effective for searching a document.
Return ONLY the rewritten query, nothing else.

Original question: {question}

Rewritten query:""",
        input_variables=["question"]
    )
    
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.1,    
    )
    
    rewriter = prompt | llm | StrOutputParser()
    
    return rewriter

def rewrite_query(rewriter, question: str)-> str:
    
    rewritten = rewriter.invoke({"question": question})
    rewritten= rewritten.strip()
    
    print(f"\n🔄 Query rewritten:")
    print(f"   Original : {question}")
    print(f"   Rewritten: {rewritten}")
    
    return rewritten