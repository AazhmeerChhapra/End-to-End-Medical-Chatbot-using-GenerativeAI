"""All settings in one place. Values come from the .env file (see .env.example), with safe defaults."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")


def _get(name, default):
    value = os.environ.get(name, "").strip()
    return value if value else default


# Data and vector store
DATA_DIR = Path(_get("DATA_DIR", str(ROOT / "data")))
VECTOR_STORE = _get("VECTOR_STORE", "faiss").lower()          # "faiss" (local) or "pinecone"
FAISS_DIR = Path(_get("FAISS_DIR", str(ROOT / "vectorstore" / "faiss_index")))
PINECONE_API_KEY = _get("PINECONE_API_KEY", "")
PINECONE_INDEX = _get("PINECONE_INDEX", "medical-chatbot")
CHUNK_SIZE = int(_get("CHUNK_SIZE", "500"))
CHUNK_OVERLAP = int(_get("CHUNK_OVERLAP", "20"))
TOP_K = int(_get("TOP_K", "2"))

# Embeddings (384-dimensional, runs on CPU)
EMBEDDING_MODEL = _get("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

# Answer model
LLM_BACKEND = _get("LLM_BACKEND", "ollama").lower()          # "ollama" or "ctransformers"
OLLAMA_MODEL = _get("OLLAMA_MODEL", "llama2:7b-chat")
OLLAMA_BASE_URL = _get("OLLAMA_BASE_URL", "http://localhost:11434")
CTRANSFORMERS_MODEL_PATH = _get("CTRANSFORMERS_MODEL_PATH", str(ROOT / "model" / "llama-2-7b-chat.Q4_0.gguf"))
TEMPERATURE = float(_get("TEMPERATURE", "0.8"))
MAX_NEW_TOKENS = int(_get("MAX_NEW_TOKENS", "512"))

# Evaluation judge (local, through Ollama)
JUDGE_MODEL = _get("JUDGE_MODEL", "qwen2.5:7b")
