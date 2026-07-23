from pathlib import Path

# Project Root
BASE_DIR = Path(__file__).resolve().parent.parent

# Folder containing PDFs
DATA_PATH = BASE_DIR / "data"

# Chroma Database Folder
CHROMA_PATH = BASE_DIR / "chroma_db"

# Embedding Model
EMBEDDING_MODEL = "all-MiniLM-L6-v2"

# Ollama Model
LLM_MODEL = "qwen2.5:0.5b"

# Website Fallback
WEBSITE = "https://techolas.com"