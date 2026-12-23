
import os
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()  # Loads variables from the .env file

BASE_DIR = Path(__file__).resolve().parent.parent  # Project root directory

DATA_DIR = BASE_DIR / "data"  # Folder containing your PDF documents

CHROMA_DIR = BASE_DIR / "chroma_db"  # Persistent vector database location

STORAGE_DIR = BASE_DIR / "storage"  # Stores parent documents and metadata

API_KEY = os.getenv("GOOGLE_API_KEY")  # Reads Gemini API key from environment

if not API_KEY:
    raise ValueError("GOOGLE_API_KEY is missing from .env")  # Stop if API key is unavailable

LLM_MODEL = "gemini-3.5-flash-lite"  # Gemini model used for text generation

EMBEDDING_MODEL = "models/gemini-embedding-001"  # Gemini embedding model

CHUNK_SIZE = 1500  # Child chunk size in characters, not tokens

CHUNK_OVERLAP = 200  # Repeats 200 characters between adjacent chunks

PARENT_CHUNK_SIZE = 4000  # Larger chunk returned after child retrieval

PARENT_CHUNK_OVERLAP = 300  # Overlap between parent chunks

TOP_K_VECTOR = 10  # Number of vector search candidates

TOP_K_BM25 = 10  # Number of BM25 search candidates

TOP_K_RERANK = 5  # Number of documents retained after reranking

MAX_QUERY_VARIATIONS = 3  # Number of alternative queries to generate
