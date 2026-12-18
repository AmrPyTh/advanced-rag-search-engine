from pathlib import Path
import fitz

from src.ingestion.metadata_extractor import (
    extract_pdf_metadata,
    generate_page_id,
)


def load_pdf(file_path: str) -> list[dict]:

    path = Path(file_path)

    if not path.is_file():
        raise FileNotFoundError(f"File not found: {file_path}")

    metadata = extract_pdf_metadata(file_path)

    documents = []

    with fitz.open(path) as pdf:

        for page_number, page in enumerate(pdf, start=1):

            text = page.get_text("text")

            document = {
                "document_id": metadata["document_id"],

                "page_id": generate_page_id(
                    metadata["document_id"],
                    page_number
                ),

                "text": text,

                "metadata": {
                    "filename": metadata["filename"],
                    "title": metadata["title"],
                    "author": metadata["author"],
                    "file_type": metadata["file_type"],
                    "page_number": page_number,
                    "total_pages": metadata["total_pages"],
                },
            }

            documents.append(document)

    return documents