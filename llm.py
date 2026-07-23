"""
llm.py

Local LLM wrapper using Ollama.
"""

import ollama
from utils.config import LLM_MODEL


class LocalLLM:
    """
    Wrapper for Ollama Qwen model.
    """

    def __init__(self):
        self.model = LLM_MODEL

    def build_prompt(self, context: str, question: str) -> str:
        """
        Build the RAG prompt.
        """

        return f"""
You are a helpful Techolas syllabus assistant.

Answer ONLY from the provided context.

Rules:
1. Do NOT make up information.
2. If the answer is not in the context, reply exactly:
   "I don't know based on the available information."
3. Keep answers short and accurate.
4. Mention the source only if available.

=========================
Context
=========================

{context}

=========================
Question
=========================

{question}

=========================
Answer
=========================
"""

    def generate(self, context: str, question: str) -> str:
        """
        Generate answer using Ollama.
        """

        prompt = self.build_prompt(context, question)

        response = ollama.chat(
            model=self.model,
            messages=[
                {
                    "role": "user",
                    "content": prompt
                }
            ]
        )

        return response["message"]["content"].strip()