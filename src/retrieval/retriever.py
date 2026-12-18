class Retriever:

    def __init__(self, embedding_model, vector_store):

        self.embedding_model = embedding_model
        self.vector_store = vector_store

    def retrieve(
        self,
        query,
        top_k=5,
        document_id=None,
        similarity_threshold=None
    ):

        # Step 1: Query Embedding
        query_embedding = self.embedding_model.encode([query])

        # Step 2: Vector Search
        results = self.vector_store.search(
            query_embedding,
            top_k=top_k,
            document_id=document_id
        )

        # Step 3: Similarity Filtering
        if similarity_threshold is not None:

            results = [
                result
                for result in results
                if result["score"] >= similarity_threshold
            ]

        return results