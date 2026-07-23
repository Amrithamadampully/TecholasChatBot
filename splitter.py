"""
splitter.py

Splits PDF text into overlapping chunks for RAG.
"""

from typing import List


def split_text(
    text: str,
    chunk_size: int = 500,
    chunk_overlap: int = 100
) -> List[str]:
    """
    Split text into overlapping chunks.

    Args:
        text: Full document text.
        chunk_size: Maximum characters per chunk.
        chunk_overlap: Overlap between consecutive chunks.

    Returns:
        List of text chunks.
    """

    if not text.strip():
        return []

    chunks = []
    start = 0
    text_length = len(text)

    while start < text_length:

        end = min(start + chunk_size, text_length)

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        # Move start forward while keeping overlap
        start += chunk_size - chunk_overlap

    return chunks


def split_documents(
    documents: list,
    chunk_size: int = 500,
    chunk_overlap: int = 100
):
    """
    Split all loaded PDF documents.

    Args:
        documents: Output from loader.load_all_pdfs()

    Returns:
        List of chunk dictionaries.
    """

    all_chunks = []

    for doc in documents:

        source = doc["source"]
        text = doc["text"]

        chunks = split_text(
            text=text,
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap
        )

        for i, chunk in enumerate(chunks):

            all_chunks.append(
                {
                    "id": f"{source}_{i}",
                    "source": source,
                    "chunk": chunk
                }
            )

    return all_chunks


# --------------------------
# Testing
# --------------------------
if __name__ == "__main__":

    sample = """
    Artificial Intelligence is transforming education.
    Techolas provides AI Full Stack Development,
    Data Science, Business Analytics and
    Data Analytics with Generative AI courses.
    """

    chunks = split_text(sample, chunk_size=80, chunk_overlap=20)

    print("=" * 60)

    for i, c in enumerate(chunks, start=1):
        print(f"Chunk {i}")
        print(c)
        print("-" * 60)