import hashlib
import re

from src.ingestion.chunker import tokenizer


CHUNK_SIZE = 200
CHUNK_OVERLAP = 40
STRATEGY = "recursive_v1"

def count_tokens(text: str) -> int:
    return len(
        tokenizer.encode(
            text,
            add_special_tokens=False,
            truncation=False,
        )
    )

def split_ranges(
    text: str,
    start: int,
    end: int,
    chunk_size: int,
    level: int = 0,
) -> list[tuple[int, int]]:

    segment = text[start:end]

    if not segment.strip():
        return []

    if count_tokens(segment) <= chunk_size:
        return [(start, end)]

    separators = [
        r"\n\n",
        r"(?<=[.!?])\s+",
        r"\s+",
    ]

    if level >= len(separators):

        encoded = tokenizer(
            segment,
            add_special_tokens=False,
            truncation=False,
            return_offsets_mapping=True,
        )

        offsets = encoded["offset_mapping"]

        ranges = []

        for i in range(0, len(offsets), chunk_size):

            j = min(i + chunk_size, len(offsets))

            ranges.append((
                start + offsets[i][0],
                start + offsets[j - 1][1],
            ))

        return ranges

    pattern = separators[level]

    boundaries = [
        match.end()
        for match in re.finditer(pattern, segment)
    ]

    if not boundaries:
        return split_ranges(
            text, start, end, chunk_size, level + 1
        )

    positions = [0] + boundaries + [len(segment)]

    result = []

    for left, right in zip(positions[:-1], positions[1:]):

        if left == right:
            continue

        result.extend(
            split_ranges(
                text,
                start + left,
                start + right,
                chunk_size,
                level + 1,
            )
        )

    return result

def merge_ranges(
    text: str,
    ranges: list[tuple[int, int]],
    chunk_size: int,
    chunk_overlap: int,
) -> list[tuple[int, int]]:

    if not ranges:
        return []

    merged = []

    current_start = ranges[0][0]
    current_end = ranges[0][1]

    for next_start, next_end in ranges[1:]:

        candidate = text[current_start:next_end]

        if count_tokens(candidate) <= chunk_size:
            current_end = next_end
            continue

        merged.append((current_start, current_end))

        overlap_start = current_end

        overlap_text = text[current_start:current_end]

        encoded = tokenizer(
            overlap_text,
            add_special_tokens=False,
            return_offsets_mapping=True,
        )

        offsets = encoded["offset_mapping"]

        if chunk_overlap > 0 and offsets:
            overlap_index = max(
                0,
                len(offsets) - chunk_overlap
            )

            overlap_start = (
                current_start + offsets[overlap_index][0]
            )

        if count_tokens(text[overlap_start:next_end]) <= chunk_size:
            current_start = overlap_start
        else:
            current_start = next_start

        current_end = next_end

    merged.append((current_start, current_end))

    return merged

def recursive_chunk_document(
    document: dict,
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if not 0 <= chunk_overlap < chunk_size:
        raise ValueError("Invalid chunk_overlap")

    text = document["text"]

    if not text.strip():
        return []

    ranges = split_ranges(
        text,
        start=0,
        end=len(text),
        chunk_size=chunk_size,
    )

    merged_ranges = merge_ranges(
        text,
        ranges,
        chunk_size,
        chunk_overlap,
    )

    chunks = []

    for index, (start, end) in enumerate(merged_ranges):

        chunk_text = text[start:end]

        value = (
            f"{document['page_id']}:"
            f"{STRATEGY}:{chunk_size}:"
            f"{chunk_overlap}:{index}"
        )

        chunk_id = hashlib.sha256(
            value.encode("utf-8")
        ).hexdigest()

        chunk = {
            "chunk_id": f"chunk_{chunk_id}",
            "document_id": document["document_id"],
            "page_id": document["page_id"],
            "text": chunk_text,
            "metadata": {
                **document["metadata"],
                "chunk_index": index,
                "token_count": count_tokens(chunk_text),
                "char_start": start,
                "char_end": end,
                "chunking_strategy": STRATEGY,
                "chunk_size": chunk_size,
                "chunk_overlap": chunk_overlap,
            },
        }

        chunks.append(chunk)

    return chunks

def recursive_chunk_documents(
    documents: list[dict],
    chunk_size: int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> list[dict]:

    all_chunks = []

    for document in documents:

        all_chunks.extend(
            recursive_chunk_document(
                document,
                chunk_size=chunk_size,
                chunk_overlap=chunk_overlap,
            )
        )

    return all_chunks

    