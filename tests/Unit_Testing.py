import numpy as np

from src.retrieval.retriever import Retriever


class FakeEmbeddingModel:

    def encode(self, texts):

        return np.array(
            [[1.0, 0.0, 0.0]],
            dtype=np.float32
        )

class FakeVectorStore:

    def __init__(self):

        self.received_embedding = None
        self.received_top_k = None
        self.received_document_id = None

    def search(
        self,
        query_embedding,
        top_k=5,
        document_id=None
    ):

        self.received_embedding = query_embedding
        self.received_top_k = top_k
        self.received_document_id = document_id

        return [
            {
                "text": "Multi-head attention explanation",
                "score": 0.90,
                "metadata": {
                    "page_number": 5
                }
            }
        ]

def test_retriever():

    embedding_model = FakeEmbeddingModel()

    vector_store = FakeVectorStore()

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store
    )

    results = retriever.retrieve(
        query="What is Multi-Head Attention?",
        top_k=3,
        document_id="doc_123"
    )

    # Check embedding
    np.testing.assert_array_equal(
        vector_store.received_embedding,
        np.array(
            [[1.0, 0.0, 0.0]],
            dtype=np.float32
        )
    )

    # Check top_k
    assert vector_store.received_top_k == 3

    # Check document_id
    assert vector_store.received_document_id == "doc_123"

    # Check results
    assert len(results) == 1

    assert results[0]["score"] == 0.90

    assert results[0]["metadata"]["page_number"] == 5

def test_similarity_threshold():

    embedding_model = FakeEmbeddingModel()

    class FakeVectorStore:

        def search(
            self,
            query_embedding,
            top_k=5,
            document_id=None
        ):
            return [
                {"text": "Chunk 1", "score": 0.91},
                {"text": "Chunk 2", "score": 0.68},
                {"text": "Chunk 3", "score": 0.55},
            ][:top_k]

    vector_store = FakeVectorStore()

    retriever = Retriever(
        embedding_model=embedding_model,
        vector_store=vector_store
    )

    # Test 1: Filtering Enabled
    results = retriever.retrieve(
        query="What is attention?",
        top_k=3,
        similarity_threshold=0.70
    )

    assert len(results) == 1
    assert results[0]["score"] == 0.91

    # Test 2: Filtering Disabled
    results = retriever.retrieve(
        query="What is attention?",
        top_k=3,
        similarity_threshold=None
    )

    assert len(results) == 3

    # Test 3: No Matching Results
    results = retriever.retrieve(
        query="What is attention?",
        top_k=3,
        similarity_threshold=0.95
    )

    assert results == []