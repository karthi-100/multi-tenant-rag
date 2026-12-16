import hashlib
import os
import re
import shutil
from pathlib import Path

import chromadb
from dotenv import load_dotenv
import fitz  # pymupdf
from google.genai import Client, types
from pathlib import Path
from langchain_text_splitters import RecursiveCharacterTextSplitter

load_dotenv()
ai_client = Client(api_key=os.environ.get("GEMINI_API_KEY"))
chromclient = chromadb.PersistentClient(path="./chroma_db")
collection = chromclient.get_or_create_collection(
    name = "tenant_pdf_docs",
    metadata = {"hnsw:space":"cosine"}
)

text_splitter =  RecursiveCharacterTextSplitter(
    chunk_size=1200,
    chunk_overlap=180,
    separators=["\n\n", "\n", ". ", "? ", "! ", " ", ""],
    keep_separator=True,
)

docs_path = Path("./docs")

#loading embed model
def embed_batch(texts: list[str],
    task_type: str = "RETRIEVAL_DOCUMENT",
    output_dim: int = 768) -> list[list[float]]:
    "Embed text in batches of 50 using 768 dim as default"
    embeddings: list[list[float]] = []
    for i in range(0, len(texts), 50):
        batch = texts[i: i+50] #batch size instead of making 1200 char of chunk at a time in api we split it into 50 for fast api calls
        response = ai_client.models.embed_content(
            model="gemini-embedding-001",
            contents=batch,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=output_dim,
            ),
        )
        embeddings.extend([item.values for item in response.embeddings])
    return embeddings


#chunking
def extract_pdf_pages(pdf_path: Path) -> list[dict]:
    """Extract cleaned text per page so citations keep exact page numbers."""
    doc = fitz.open(pdf_path)
    pages = []
    for page_num, page in enumerate(doc, start=1):
        raw_text = page.get_text("text")
        # Preserve paragraph breaks while normalizing stray spaces
        paragraphs = [
            " ".join(p.split()) for p in raw_text.split("\n\n") if p.strip()
        ]
        cleaned = "\n\n".join(paragraphs)
        if cleaned:
            pages.append({"page": page_num, "text": cleaned})
    return pages


def chunking():
    "Chunking the extracted pdfs"
    if not docs_path.exists():
        raise FileNotFoundError("no files found for chunking")

    for tenant_dir in sorted(docs_path.iterdir()):
        if not tenant_dir.is_dir():
            continue
        tenant_id = tenant_dir.name
        for pdf_file in sorted(tenant_dir.glob("*.pdf")):
            collection.delete(
                    where={
                        "$and":[
                            {"tenant_id":tenant_id},
                            {"doc_name":pdf_file.name}
                    ]
                }
            )
            ids, texts, metadata = [], [], []
            for page_data in extract_pdf_pages(pdf_file):
                chunks  =  text_splitter.split_text(page_data["text"])
                for idx, chunk in enumerate(chunks):
                    content_hash = hashlib.sha256(chunk.encode("utf-8")).hexdigest()[:12]
                    chunk_id =(
                        f"{tenant_id}_{pdf_file.stem}_p{page_data['page']}_{idx}_{content_hash}"
                    )
                    ids.append(chunk_id)
                    texts.append(chunk)
                    metadata.append({
                        "tenant_id":tenant_id,
                        "doc_name": pdf_file.name,
                        "page":page_data["page"],
                        "content_path":content_hash
                    })
            if texts:
                vectors = embed_batch(
                    texts,
                    task_type="RETRIEVAL_DOCUMENT",
                    output_dim=768,
                )
                collection.upsert(
                    ids=ids,
                    documents=texts,
                    embeddings=vectors,
                    metadatas=metadata,
                )
                print(f"  [OK] {pdf_file.name}: {len(texts)} chunks stored")


if __name__ == "__main__":
    chunking()
    pass