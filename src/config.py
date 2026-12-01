"""Central settings for AskAgent. Change values here, not inside other files."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()  # reads GROQ_API_KEY etc. from a local .env file (never commit it)

ROOT = Path(__file__).resolve().parent.parent
RAW_DIR = ROOT / "data" / "raw"            # put your downloaded documents here
MANIFEST = ROOT / "data" / "manifest.csv"  # one row per document: id, title, source, date, file, pages
CHROMA_DIR = ROOT / "data" / "chroma"      # the vector database is saved here
COLLECTION = "campus_docs"

# --- Embeddings ---
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

# --- Chunking ---
# all-MiniLM-L6-v2 only reads the first 256 word-piece tokens of any input and
# silently ignores the rest. A 300-token chunk would lose its tail, so we use
# 200 tokens (counted with the model's own tokenizer) and 40 tokens of overlap.
CHUNK_TOKENS = 200
OVERLAP_TOKENS = 40

# --- Retrieval ---
TOP_K = 5
# If even the best chunk is less similar than this (cosine, 0..1), we refuse
# without calling the LLM. Tune it on your test set (see eval/check_retrieval.py).
MIN_SIMILARITY = 0.40

# HyDE: search with a made-up answer instead of the question (turned on with --hyde)
USE_HYDE = False

# --- LLM (Groq free tier) ---
GROQ_API_KEY = os.getenv("GROQ_API_KEY")
# Check https://console.groq.com/docs/models for currently available models.
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-20b")

REFUSAL = "I don't know based on the available documents."
