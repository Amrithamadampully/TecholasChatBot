"""
vectorstore.py

Creates and manages the ChromaDB vector database.
"""

import chromadb
from chromadb.config import Settings

from utils.config import CHROMA_PATH


class VectorStore:

    def __init__(self):

        self.client = chromadb.PersistentClient(
            path=str(CHROMA_PATH),
            settings=Settings(anonymized_telemetry=False)
        )

        self.collection = self.client.get_or_create_collection(
            name="techolas_syllabus"
        )

    # -------------------------------------
    # Add documents to Chroma
    # -------------------------------------
    def add_documents(self, chunks, embeddings):

        ids = []
        documents = []
        metadatas = []

        for chunk in chunks:

            ids.append(chunk["id"])

            documents.append(chunk["chunk"])

            metadatas.append(
                {
                    "source": chunk["source"]
                }
            )

        existing = self.collection.count()

        if existing > 0:
            print(f"Collection already contains {existing} documents.")
            return

        self.collection.add(
            ids=ids,
            documents=documents,
            embeddings=embeddings,
            metadatas=metadatas
        )

        print(f"Inserted {len(ids)} chunks into ChromaDB.")

    # -------------------------------------
    # Search
    # -------------------------------------
    def search(
        self,
        query_embedding,
        top_k=5
    ):

        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k
        )

        return results

    # -------------------------------------
    # Collection Info
    # -------------------------------------
    def count(self):

        return self.collection.count()

    # -------------------------------------
    # Delete all documents
    # -------------------------------------
    def clear(self):

        self.client.delete_collection("techolas_syllabus")

        self.collection = self.client.get_or_create_collection(
            name="techolas_syllabus"
        )

        print("Collection cleared.")