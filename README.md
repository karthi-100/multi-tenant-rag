# Multi-Tenant RAG

A local, multi-tenant Retrieval-Augmented Generation (RAG) pipeline over PDF documents. Each tenant's documents are stored and searched separately, answers are generated with Google Gemini, and every answer carries page-level citations.

## Features

- **Tenant isolation** via metadata pre-filtering in ChromaDB (`tenant_id` on every chunk and every query).
- **Page-aware chunking** with PyMuPDF and LangChain's `RecursiveCharacterTextSplitter`. Chunks never cross page boundaries, so citations point to the right page.
- **Idempotent ingestion.** Re-running ingestion replaces a document's old chunks. Chunk IDs include a content hash.
- **Hybrid retrieval.** Dense vector search (Gemini embeddings) and BM25 keyword search, fused with Reciprocal Rank Fusion (RRF).
- **Cross-encoder re-ranking** with FlashRank (`ms-marco-MiniLM-L-12-v2`, CPU, ONNX).
- **Guardrails:**
  - A pre-generation score threshold blocks weakly relevant context.
  - Context is treated as untrusted data in the prompt.
  - A post-generation check rejects answers without valid `[S#]` citations.
  - Temperature is set to 0.

## Architecture

```
PDFs (docs/<tenant>/*.pdf)
  │
  ▼  ingestion_pipeline_offline.py
  PyMuPDF text extraction (per page)
  → RecursiveCharacterTextSplitter (1200 chars, 180 overlap)
  → Gemini embeddings (gemini-embedding-001, 768 dims, RETRIEVAL_DOCUMENT)
  → ChromaDB collection "tenant_pdf_docs" (cosine, ./chroma_db)

Question + tenant_id
  │
  ▼  retreival_pipeline.py
  Filter chunks by tenant_id
  → Dense search (top 15) + BM25 (top 15)
  → RRF fusion → shortlist of 15
  → FlashRank re-ranking
  → Score gate (min_rerank_score = 0.25)
  → Gemini 2.5 Flash answer with [S#] citations
  → Citation check → answer + sources
```

## Project structure

| Path | Purpose |
| --- | --- |
| `ingestion_pipeline_offline.py` | Extracts, chunks, embeds, and stores PDFs in ChromaDB. |
| `retreival_pipeline.py` | Retrieval, re-ranking, generation, and guardrails. Exposes `ask(tenant_id, question)`. |
| `dataset_snapshot.py` | Downloads sample PDFs from the `mrjvenky18/docuweave-bench` Hugging Face dataset into `sample_pdfs/` and copies them into `docs/tenant_*`. |
| `main.py` | Placeholder entry point. |
| `docs/tenant_a/`, `docs/tenant_b/`, `docs/tenant_c/` | Input PDFs, one folder per tenant. |
| `sample_pdfs/` | Downloaded dataset (ignored by git). |
| `chroma_db/` | Persistent vector store (ignored by git). |
| `.cache/` | FlashRank model cache (ignored by git). |

## Prerequisites

- Python 3.12 (see `.python-version`)
- [uv](https://docs.astral.sh/uv/) (recommended) or pip
- A Google Gemini API key

## Setup

```bash
# 1. Install dependencies
uv sync

# 2. Add your API key
echo "GEMINI_API_KEY=your_key_here" > .env
```

`requirement.txt` lists the same dependencies for pip users (`pip install -r requirement.txt`).

## Usage

### 1. Get sample documents (optional)

```bash
uv run python dataset_snapshot.py
```

This downloads the dataset and fills `docs/tenant_a` (technical), `docs/tenant_b` (legal), and `docs/tenant_c` (financial), with up to five PDFs each. Hugging Face access may be required.

To use your own documents, put PDFs into `docs/<tenant_id>/`.

### 2. Ingest documents

```bash
uv run python ingestion_pipeline_offline.py
```

Each PDF is chunked, embedded, and upserted into ChromaDB. Progress is printed per file.

### 3. Ask a question

```python
from retreival_pipeline import ask

result = ask("tenant_a", "What does the paper conclude?")
print(result["answer"])
print(result["sources"])   # [{"tag": "S1", "doc": "...pdf", "page": 3, "score": 0.91}, ...]
print(result["gate"])      # "passed", "blocked_pre_generation", or "blocked_post_generation"
```

Possible `gate` values:

| Gate | Meaning |
| --- | --- |
| `passed` | Answer generated and citations verified. |
| `blocked_pre_generation` | Retrieved context scored below the threshold, so no LLM call was made. |
| `blocked_post_generation` | The model's answer had missing or out-of-range citations. |

Running `retreival_pipeline.py` directly executes a demo query. This is a known issue; see below.

## Configuration

| Setting | Location | Default |
| --- | --- | --- |
| Chunk size / overlap | `ingestion_pipeline_offline.py` | 1200 / 180 characters |
| Embedding model and dimensions | both pipeline files | `gemini-embedding-001`, 768 |
| Vector store path | both pipeline files | `./chroma_db` |
| Candidates per retriever (`stage1_k`) | `retrieve_and_rerank` | 15 |
| Results returned (`k`) | `retrieve_and_rerank` | 15 |
| RRF constant | `reciprocal_rank_fusion` | 60 |
| Score threshold | `ask` (`min_rerank_score`) | 0.25 |
| Generation model | `ask` | `gemini-2.5-flash`, temperature 0 |

## Known issues

- **BM25 ranking is lost.** `bm25_ranked_ids` in `retreival_pipeline.py` is built as a set, so RRF assigns arbitrary ranks to the BM25 results. Change it to an ordered list.
- **Import has side effects.** `retreival_pipeline.py` calls `ask(...)` at module level, so importing it makes a Gemini API call. Move that call under `if __name__ == "__main__":`.
- **Citations are checked for range only.** A valid `[S#]` tag does not prove that the claim is supported by the chunk.
- **Per-query BM25 rebuild.** Each query loads all of a tenant's chunks and rebuilds the BM25 index. This is fine for small corpora but will not scale.
- **Stale project files.** `main.py` is a placeholder, and the file name `retreival_pipeline.py` is misspelled.

## Roadmap

- Fix the issues above and add an evaluation set (retrieval recall/MRR and answer faithfulness).
- Query rewriting or multi-query retrieval.
- Contextual chunk headers and parent-child retrieval.
- Table-aware and OCR-capable PDF parsing.
- A FastAPI endpoint (dependencies are already listed).
- Per-document access control inside a tenant.
