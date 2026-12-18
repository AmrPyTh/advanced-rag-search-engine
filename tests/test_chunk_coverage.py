from src.ingestion.pipeline import process_pdf
from src.ingestion.chunker import chunk_documents
from src.ingestion.recursive_chunker import recursive_chunk_documents


documents = process_pdf("data/raw/Attention.pdf")

fixed_chunks = chunk_documents(
    documents,
    chunk_size=200,
    chunk_overlap=40,
)

recursive_chunks = recursive_chunk_documents(
    documents,
    chunk_size=200,
    chunk_overlap=40,
)


def calculate_coverage(documents, chunks):

    total_characters = 0
    covered_characters = 0

    for document in documents:

        text = document["text"]

        coverage = [False] * len(text)

        page_chunks = [
            chunk
            for chunk in chunks
            if chunk["page_id"] == document["page_id"]
        ]

        for chunk in page_chunks:

            start = chunk["metadata"]["char_start"]
            end = chunk["metadata"]["char_end"]

            for i in range(start, end):
                coverage[i] = True

        # Count non-whitespace characters only
        for i, char in enumerate(text):

            if not char.isspace():

                total_characters += 1

                if coverage[i]:
                    covered_characters += 1

    if total_characters == 0:
        return 100.0

    return (
        covered_characters / total_characters
    ) * 100


fixed_coverage = calculate_coverage(
    documents,
    fixed_chunks,
)

recursive_coverage = calculate_coverage(
    documents,
    recursive_chunks,
)

print("=" * 50)
print("CHUNK COVERAGE RESULTS")
print("=" * 50)

print(f"Fixed Coverage: {fixed_coverage:.2f}%")
print(f"Recursive Coverage: {recursive_coverage:.2f}%")

def test_fixed_coverage():
    assert fixed_coverage == 100.0


def test_recursive_coverage():
    assert recursive_coverage == 100.0