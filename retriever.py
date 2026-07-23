"""
retriever.py

Retrieves relevant syllabus chunks from ChromaDB.
"""

from rag.embeddings import EmbeddingModel
from rag.vectorstore import VectorStore


class Retriever:

    def __init__(self):

        self.embedder = EmbeddingModel()
        self.vectorstore = VectorStore()

    def retrieve(
        self,
        question: str,
        top_k: int = 3,
        threshold: float = 1.20
    ):
        """
        Retrieve relevant chunks.

        Returns:
            {
                "found": bool,
                "context": str,
                "documents": list,
                "score": float
            }
        """

        query_embedding = self.embedder.embed_query(question)

        results = self.vectorstore.search(
            query_embedding=query_embedding,
            top_k=top_k
        )

        documents = results["documents"][0]
        metadatas = results["metadatas"][0]

        # Chroma returns distances (lower is better)
        distances = results.get("distances", [[999]])[0]

        best_distance = distances[0]

        context = ""

        for i in range(len(documents)):

            context += (
                f"\n\nSource: {metadatas[i]['source']}\n"
                f"{documents[i]}"
            )

        return {
            "found": best_distance < threshold,
            "score": best_distance,
            "context": context.strip(),
            "documents": documents,
            "sources": metadatas
        }