"""
graph/workflow.py

Creates the LangGraph workflow.
"""

from langgraph.graph import StateGraph
from langgraph.graph import END

from graph.state import ChatState

from graph.nodes import (
    retrieve_pdf,
    retrieve_website,
    generate_answer,
    router
)


builder = StateGraph(ChatState)

# Nodes
builder.add_node("pdf", retrieve_pdf)

builder.add_node("website", retrieve_website)

builder.add_node("answer", generate_answer)

# Entry
builder.set_entry_point("pdf")

# Conditional routing
builder.add_conditional_edges(
    "pdf",
    router,
    {
        "answer": "answer",
        "website": "website"
    }
)

# Website always goes to answer
builder.add_edge("website", "answer")

# Finish
builder.add_edge("answer", END)

graph = builder.compile()