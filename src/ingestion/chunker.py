import hashlib

from transformers import AutoTokenizer


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"

CHUNK_SIZE = 200
CHUNK_OVERLAP = 40


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

def generate_chunk_id(
    page_id: str,
    chunk_index: int,
    chunk_size: int,
    chunk_overlap: int,
) -> str:

    value = (
        f"{page_id}:"
        f"{chunk_index}:"
        f"{chunk_size}:"
        f"{chunk_overlap}"
    )

    chunk_hash = hashlib.sha256(
        value.encode("utf-8")
    ).hexdigest()

    return f"chunk_{chunk_hash}"

def chunk_document(
    document: dict,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError(
            "chunk_overlap must be between 0 and chunk_size"
        )

    text = document["text"]

    if not text.strip():
        return []

    encoded = tokenizer(
        text,
        add_special_tokens=False,
        truncation=False,
        return_offsets_mapping=True,
    )

    token_ids = encoded["input_ids"]
    offsets = encoded["offset_mapping"]

    chunks = []

    step = chunk_size - chunk_overlap

    for start in range(0, len(token_ids), step):

        end = min(start + chunk_size, len(token_ids))

        start_char = offsets[start][0]
        end_char = offsets[end - 1][1]

        chunk_text = text[start_char:end_char]

        if not chunk_text.strip():
            continue

        chunk_index = len(chunks)

        chunk = {
            "chunk_id": generate_chunk_id(
                document["page_id"],
                chunk_index,
                chunk_size,
                chunk_overlap,
            ),
            "document_id": document["document_id"],
            "page_id": document["page_id"],
            "text": chunk_text,
            "metadata": {
                **document["metadata"],
                "chunk_index": chunk_index,
                "token_count": end - start,
                "token_start": start,
                "token_end": end,
                "char_start": start_char,
                "char_end": end_char,
                "chunking_strategy": "fixed_token_offsets_v1",
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            },
        }

        chunks.append(chunk)

        if end == len(token_ids):
            break

    return chunks

def chunk_documents(
    documents: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:

    all_chunks = []

    for document in documents:

        chunks = chunk_document(
            document,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
        )

        all_chunks.extend(chunks)

    return all_chunks