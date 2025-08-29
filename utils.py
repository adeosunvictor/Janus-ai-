# utils.py (REPLACE)

import os
import logging
from langchain_community.vectorstores import FAISS
from langchain_google_genai import GoogleGenerativeAIEmbeddings

VECTOR_DIR = "vectorstore"           # directory, not a single file
INDEX_NAME = "notes_index"           # FAISS will create index.faiss + index.pkl here

def get_logger(name: str = "unisync"):
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s] [%(levelname)s] %(name)s: %(message)s", "%Y-%m-%d %H:%M:%S"
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
    return logger

def load_embeddings():
    # Requires GEMINI_API_KEY in env (loaded via python-dotenv or hosting env)
    return GoogleGenerativeAIEmbeddings(model="models/embedding-001")

def ensure_vector_dir():
    os.makedirs(VECTOR_DIR, exist_ok=True)
    return VECTOR_DIR

def save_faiss_index(texts, metadatas=None):
    embeddings = load_embeddings()
    ensure_vector_dir()
    db = FAISS.from_texts(texts, embedding=embeddings, metadatas=metadatas)
    db.save_local(os.path.join(VECTOR_DIR, INDEX_NAME))
    return db

def load_faiss_index():
    embeddings = load_embeddings()
    path = os.path.join(VECTOR_DIR, INDEX_NAME)
    if not os.path.exists(path):
        raise FileNotFoundError(f"FAISS index not found at {path}")
    return FAISS.load_local(path, embeddings, allow_dangerous_deserialization=True)
