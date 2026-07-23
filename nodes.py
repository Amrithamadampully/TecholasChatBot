

from rag.retriever import Retriever
from rag.website import WebsiteRetriever
from rag.llm import LocalLLM

retriever = Retriever()
website = WebsiteRetriever()
llm = LocalLLM()


# -------------------------
# Retrieve from PDF
# -------------------------
def retrieve_pdf(state):

    result = retriever.retrieve(state["question"])

    state["context"] = result["context"]
    state["found"] = result["found"]
    state["source"] = "PDF"

    return state


# -------------------------
# Website Fallback
# -------------------------
def retrieve_website(state):

    result = website.search(state["question"])

    state["context"] = result["context"]
    state["found"] = result["found"]
    state["source"] = "Website"

    return state


# -------------------------
# Generate Answer
# -------------------------
def generate_answer(state):

    if not state["found"]:

        state["answer"] = (
            "I don't know based on the available information."
        )

        return state

    state["answer"] = llm.generate(
        context=state["context"],
        question=state["question"]
    )

    return state


# -------------------------
# Router
# -------------------------
def router(state):

    if state["found"]:
        return "answer"

    return "website"