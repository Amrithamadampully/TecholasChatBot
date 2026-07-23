

from typing import TypedDict


class ChatState(TypedDict):
    question: str

    context: str

    answer: str

    source: str

    found: bool