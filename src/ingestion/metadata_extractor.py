import hashlib
from pathlib import Path
import fitz


def generate_document_id(file_path: str) -> str:
    """Generate a stable ID based on file content."""

    path = Path(file_path)

    hasher = hashlib.sha256()

    with path.open("rb") as file:
        for block in iter(lambda: file.read(1024 * 1024), b""):
            hasher.update(block)

    return f"doc_{hasher.hexdigest()}"


def generate_page_id(document_id: str, page_number: int) -> str:
    """Generate a stable ID for a page."""

    value = f"{document_id}:page:{page_number}"

    page_hash = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()

    return f"page_{page_hash}"


def extract_pdf_metadata(file_path: str) -> dict:
    """Extract metadata from a PDF file."""

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    document_id = generate_document_id(file_path)

    with fitz.open(path) as pdf:
        pdf_metadata = pdf.metadata or {}

        metadata = {
            "document_id": document_id,
            "filename": path.name,
            "file_type": "pdf",
            "title": pdf_metadata.get("title") or path.stem,
            "author": pdf_metadata.get("author") or None,
            "total_pages": len(pdf),
            "file_size_bytes": path.stat().st_size,
        }

    return metadata