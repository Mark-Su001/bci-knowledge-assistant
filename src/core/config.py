"""
Central configuration for the BCI Knowledge Assistant.

All paths, model names and retrieval parameters live here
so they can be changed in one place.
"""

import os

from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

# ==============================
# Paths
# ==============================

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent

DATA_DIR = PROJECT_ROOT / "data"

PAPERS_DIR = DATA_DIR / "papers"

DB_DIR = PROJECT_ROOT / "database" / "chroma_db"

# ==============================
# Models
# ==============================

LLM_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-pro")

LLM_API_KEY = os.getenv("DEEPSEEK_API_KEY")

LLM_BASE_URL = os.getenv(
    "DEEPSEEK_BASE_URL",
    "https://api.deepseek.com"
)

EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"

RERANKER_MODEL = "BAAI/bge-reranker-base"

# ==============================
# Retrieval Parameters
# ==============================

RETRIEVAL_K = 5

FETCH_K = 10

RERANK_CANDIDATES = 20

RRF_K = 60

COLLECTION_NAME = "BCI_papers"


def get_device():
    """Return cuda when available, cpu otherwise."""

    try:

        import torch

        return "cuda" if torch.cuda.is_available() else "cpu"

    except ImportError:

        return "cpu"
