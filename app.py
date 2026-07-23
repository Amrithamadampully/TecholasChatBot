"""
Techolas Syllabus Chatbot
Beautiful Streamlit UI
"""

import streamlit as st

from utils.config import DATA_PATH

from rag.loader import load_all_pdfs
from rag.splitter import split_documents
from rag.embeddings import EmbeddingModel
from rag.vectorstore import VectorStore

from graph.workflow import graph

# -------------------------------------------------------
# Page Config
# -------------------------------------------------------

st.set_page_config(
    page_title="Techolas AI Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

# -------------------------------------------------------
# Custom CSS
# -------------------------------------------------------

st.markdown("""
<style>

/* Background */

.stApp{
background:linear-gradient(135deg,#0f172a,#1e293b,#111827);
color:white;
}

/* Hide Streamlit menu */

#MainMenu{
visibility:hidden;
}

footer{
visibility:hidden;
}

header{
visibility:hidden;
}

/* Header Card */

.main-card{

background:rgba(255,255,255,0.08);

padding:30px;

border-radius:20px;

backdrop-filter:blur(15px);

border:1px solid rgba(255,255,255,0.1);

text-align:center;

margin-bottom:25px;

}

.main-card h1{

font-size:40px;

color:#ffffff;

margin-bottom:10px;

}

.main-card p{

font-size:18px;

color:#d1d5db;

}

/* Chat Messages */

.user-msg{

background:#2563eb;

padding:15px;

border-radius:15px;

margin:10px 0;

color:white;

}

.bot-msg{

background:#1e293b;

padding:15px;

border-radius:15px;

margin:10px 0;

border-left:5px solid #38bdf8;

color:white;

}

/* Sidebar */

section[data-testid="stSidebar"]{

background:#111827;

}

/* Chat Input */

.stChatInput input{

background:#1f2937 !important;

color:white !important;

border-radius:10px !important;

}

/* Spinner */

.stSpinner{

color:white;

}

/* Caption */

.caption{

color:#94a3b8;

font-size:14px;

}

</style>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# Header
# -------------------------------------------------------

st.markdown("""
<div class="main-card">

<h1>🤖 Techolas AI Syllabus Assistant</h1>

<p>
Ask anything about the Techolas syllabus,
course roadmap, modules, duration,
projects and learning outcomes.
</p>

</div>
""", unsafe_allow_html=True)

# -------------------------------------------------------
# Sidebar
# -------------------------------------------------------

with st.sidebar:

    st.image(
        "https://cdn-icons-png.flaticon.com/512/4712/4712109.png",
        width=120
    )

    st.title("Techolas AI")

    st.markdown("---")

    st.markdown("""
### 📚 Features

✅ PDF RAG

✅ Semantic Search

✅ ChromaDB

✅ LangGraph Workflow

✅ LLM Powered

✅ Source Citation
""")

    st.markdown("---")

    st.success("Ready to answer your syllabus questions!")

# -------------------------------------------------------
# Initialize Database
# -------------------------------------------------------

@st.cache_resource
def initialize_database():

    store = VectorStore()

    if store.count() == 0:

        with st.spinner("📚 Indexing syllabus..."):

            documents = load_all_pdfs(DATA_PATH)

            chunks = split_documents(documents)

            embedder = EmbeddingModel()

            embeddings = embedder.embed_documents(chunks)

            store.add_documents(
                chunks,
                embeddings
            )

    return store


initialize_database()

# -------------------------------------------------------
# Chat History
# -------------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []

for msg in st.session_state.messages:

    if msg["role"] == "user":

        with st.chat_message("user"):
            st.markdown(
                f"<div class='user-msg'>{msg['content']}</div>",
                unsafe_allow_html=True
            )

    else:

        with st.chat_message("assistant"):
            st.markdown(
                f"<div class='bot-msg'>{msg['content']}</div>",
                unsafe_allow_html=True
            )

# -------------------------------------------------------
# Chat Input
# -------------------------------------------------------

question = st.chat_input("💬 Ask your question...")

if question:

    st.session_state.messages.append(
        {
            "role":"user",
            "content":question
        }
    )

    with st.chat_message("user"):

        st.markdown(
            f"<div class='user-msg'>{question}</div>",
            unsafe_allow_html=True
        )

    with st.spinner("🤖 Thinking..."):

        result = graph.invoke(
            {
                "question":question,
                "context":"",
                "answer":"",
                "source":"",
                "found":False
            }
        )

    answer = result["answer"]

    source = result["source"]

    with st.chat_message("assistant"):

        st.markdown(
            f"<div class='bot-msg'>{answer}</div>",
            unsafe_allow_html=True
        )

        st.caption(f"📄 Source: {source}")

    st.session_state.messages.append(
        {
            "role":"assistant",
            "content":answer
        }
    )