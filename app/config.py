"""
Central configuration for the RAG Document Q&A Assistant.
All values can be overridden via environment variables / .env file.
"""
import os
from dotenv import load_dotenv

load_dotenv()


class Settings:
    # --- Groq LLM settings ---
    GROQ_API_KEY: str = os.getenv("GROQ_API_KEY", "")
    GROQ_MODEL: str = os.getenv("GROQ_MODEL", "llama-3.1-8b-instant")

    # --- Embedding model (runs locally, no API key needed) ---
    EMBEDDING_MODEL: str = os.getenv("EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

    # --- Chunking ---
    CHUNK_SIZE: int = int(os.getenv("CHUNK_SIZE", 1000))
    CHUNK_OVERLAP: int = int(os.getenv("CHUNK_OVERLAP", 150))

    # --- Retrieval ---
    TOP_K: int = int(os.getenv("TOP_K", 4))

    # --- Storage paths ---
    UPLOAD_DIR: str = os.getenv("UPLOAD_DIR", "uploads")
    CHROMA_DIR: str = os.getenv("CHROMA_DIR", "chroma_db")

    # --- API ---
    ALLOWED_EXTENSIONS = {".pdf", ".txt"}
    MAX_FILE_SIZE_MB: int = 20


settings = Settings()

# Make sure required directories exist at import time
os.makedirs(settings.UPLOAD_DIR, exist_ok=True)
os.makedirs(settings.CHROMA_DIR, exist_ok=True)
