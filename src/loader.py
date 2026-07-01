from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
import re


def clean_text(text: str) -> str:
    text = re.sub(r'([a-z])([A-Z])', r'\1 \2', text)
    text = re.sub(r'([0-9])([A-Za-z])', r'\1 \2', text)
    text = re.sub(r'([A-Za-z])([0-9])', r'\1 \2', text)
    text = re.sub(r'-\n(\w)', r'\1', text)
    text = text.replace('\xad', '')
    text = re.sub(r'[●•◆▪■□▶→]', '-', text)
    text = re.sub(r'[^\x00-\x7F\u00C0-\u024F\u2019\u2018\u201C\u201D]', ' ', text)
    text = re.sub(r' +', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    text = re.sub(r'\t+', ' ', text)
    text = re.sub(r'^\s*-?\s*\d+\s*-?\s*$', '', text, flags=re.MULTILINE)
    lines = text.split('\n')
    lines = [line for line in lines if len(line.strip()) != 1]
    text = '\n'.join(lines)
    return text.strip()


def detect_pdf_type(documents) -> str:
    sample = ' '.join([d.page_content for d in documents[:3]]).lower()
    if any(word in sample for word in ['abstract', 'references', 'methodology', 'conclusion']):
        return 'research_paper'
    elif any(word in sample for word in ['invoice', 'total', 'amount due', 'payment']):
        return 'invoice_finance'
    elif any(word in sample for word in ['whereas', 'hereinafter', 'clause', 'agreement']):
        return 'legal_document'
    elif any(word in sample for word in ['chapter', 'contents', 'preface']):
        return 'book'
    elif any(word in sample for word in ['experience', 'education', 'skills', 'resume', 'cv']):
        return 'resume'
    else:
        return 'general'


def load_and_chunk(pdf_path: str):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()
    print(f"✅ Loaded PDF: {len(documents)} pages found")

    pdf_type = detect_pdf_type(documents)
    print(f"📋 Detected PDF type: {pdf_type}")

    for doc in documents:
        doc.page_content = clean_text(doc.page_content)
        doc.metadata['pdf_type'] = pdf_type

    before = len(documents)
    documents = [doc for doc in documents if len(doc.page_content.strip()) > 20]
    removed = before - len(documents)
    if removed > 0:
        print(f"🗑️  Removed {removed} empty/useless pages")

    print(f"✅ Cleaned {len(documents)} pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=100,
        separators=["\n\n", "\n", ". ", ", ", " ", ""]
    )
    chunks = splitter.split_documents(documents)

    before = len(chunks)
    chunks = [c for c in chunks if len(c.page_content.strip()) > 30]
    removed = before - len(chunks)
    if removed > 0:
        print(f"🗑️  Removed {removed} tiny chunks (noise)")

    print(f"✅ Final chunk count: {len(chunks)}")
    print(f"   Sample: '{chunks[0].page_content[:120]}...'")

    return chunks