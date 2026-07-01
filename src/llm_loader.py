from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFacePipeline
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import torch
import os
from dotenv import load_dotenv

load_dotenv()


def load_gemini():
    print("⚡ Loading Gemini API...")
    llm = ChatGoogleGenerativeAI(
        model="gemini-3.1-flash-lite",
        google_api_key=os.getenv("GEMINI_API_KEY"),
        temperature=0.3,
        max_retries=3,
        timeout=30,
    )
    print("✅ Gemini ready!")
    return llm


def load_finetuned():
    print("🤖 Loading fine-tuned Phi-2 from HuggingFace...")
    print("⏳ Downloading model (~2.3GB first time, cached after)...")

    repo_id = os.getenv("HF_MODEL_REPO", "Guri9/documind-phi2-finetuned")

    tokenizer = AutoTokenizer.from_pretrained(
        repo_id,
        token=os.getenv("HF_TOKEN"),
        trust_remote_code=True
    )
    tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        repo_id,
        token=os.getenv("HF_TOKEN"),
        torch_dtype=torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
        quantization_config=None,
    )
    model.eval()

    pipe = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        max_new_tokens=256,
        do_sample=False,
        temperature=None,
        pad_token_id=tokenizer.eos_token_id,
    )

    llm = HuggingFacePipeline(pipeline=pipe)
    print("✅ Fine-tuned model ready!")
    return llm


def get_llm(model_choice: str = "gemini"):
    if model_choice == "finetuned":
        return load_finetuned()
    else:
        return load_gemini()