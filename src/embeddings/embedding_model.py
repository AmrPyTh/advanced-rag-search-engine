from sentence_transformers import SentenceTransformer
import numpy as np


MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingModel:

    def __init__(self, model_name: str = MODEL_NAME):

        self.model = SentenceTransformer(
            model_name,
            device="cpu"
        )

    def encode(self, texts: list[str]) -> np.ndarray:

        if not texts:
            return np.empty(
                (0, self.model.get_sentence_embedding_dimension()),
                dtype=np.float32
            )

        embeddings = self.model.encode(
            texts,
            batch_size=16,
            convert_to_numpy=True,
            normalize_embeddings=True,
            show_progress_bar=False,
        )

        return embeddings