from pathlib import Path

from src.ingestion.metadata_extractor import generate_document_id


def deduplicate_documents(file_paths: list[str]) -> list[str]:
    """
    Remove duplicate files based on SHA-256 content hashes.
    """

    seen_ids = set()
    unique_files = []

    for file_path in file_paths:

        path = Path(file_path)

        if not path.is_file():
            raise FileNotFoundError(f"File not found: {file_path}")

        document_id = generate_document_id(file_path)

        if document_id in seen_ids:
            print(f"Duplicate skipped: {path.name}")
            continue

        seen_ids.add(document_id)
        unique_files.append(str(path))

    return unique_files