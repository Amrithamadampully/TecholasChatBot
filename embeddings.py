"""
embeddings.py

Creates embeddings using SentenceTransformers.
"""

from sentence_transformers import SentenceTransformer
from utils.config import EMBEDDING_MODEL


class EmbeddingModel:
    """
    Wrapper class for SentenceTransformer.
    """

    def __init__(self):
        print(f"Loading embedding model: {EMBEDDING_MODEL}")
        self.model = SentenceTransformer(EMBEDDING_MODEL)

    def embed_documents(self, chunks):
        """
        Generate embeddings for multiple text chunks.

        Args:
            chunks (list): List of chunk dictionaries.

        Returns:
            list: Embedding vectors.
        """

        texts = [chunk["chunk"] for chunk in chunks]

        embeddings = self.model.encode(
            texts,
            show_progress_bar=True,
            convert_to_numpy=True
        )

        return embeddings.tolist()

    def embed_query(self, query):
        """
        Generate embedding for a user query.

        Args:
            query (str)

        Returns:
            list
        """

        embedding = self.model.encode(
            query,
            convert_to_numpy=True
        )

        return embedding.tolist()


# -----------------------------------
# Testing
# -----------------------------------

if __name__ == "__main__":

    model = EmbeddingModel()

    sample_chunks = [
        {"chunk": "Python programming language."},
        {"chunk": "Machine Learning and AI."},
        {"chunk": "Business Analytics course."}
    ]

    vectors = model.embed_documents(sample_chunks)

    print(f"Total embeddings: {len(vectors)}")
    print(f"Embedding dimension: {len(vectors[0])}")

    query = "What is AI?"

    query_vector = model.embed_query(query)

    print(f"Query vector dimension: {len(query_vector)}")