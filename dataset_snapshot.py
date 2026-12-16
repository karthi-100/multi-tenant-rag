from pathlib import Path
import shutil
from huggingface_hub import snapshot_download

# Download legal, financial, and medical PDFs alongside technical_docs
local_repo = Path(
    snapshot_download(
        repo_id="mrjvenky18/docuweave-bench",
        repo_type="dataset",
        allow_patterns=[
            "pdfs/technical_docs/*.pdf",
            "pdfs/legal_docs/*.pdf",
            "pdfs/financial_reports/*.pdf",
            "pdfs/medical_docs/*.pdf",
            "data/qa_pairs.jsonl",
        ],
        local_dir="./sample_pdfs",
    )
)

# Map each domain to a separate tenant (copy 5 PDFs per tenant so ingestion is fast)
tenant_map = {
    "tenant_a": local_repo / "pdfs" / "technical_docs",
    "tenant_b": local_repo / "pdfs" / "legal_docs",
    "tenant_c": local_repo / "pdfs" / "financial_reports",
}

for tenant_id, src_folder in tenant_map.items():
  dest_folder = Path("./docs") / tenant_id
  dest_folder.mkdir(parents=True, exist_ok=True)
  for pdf_file in sorted(src_folder.glob("*.pdf"))[:5]:
    shutil.copy2(pdf_file, dest_folder / pdf_file.name)
    print(f"Copied {pdf_file.name} -> {dest_folder}")