
import json

from pathlib import Path

from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain_chroma import Chroma

from src.config import (
    API_KEY,
    EMBEDDING_MODEL,
    CHROMA_DIR,
    STORAGE_DIR,
)

from src.document_processor import (
    load_pdf_documents,
    create_parent_chunks,
    create_child_chunks,
)

from src.contextual_retrieval import enrich_chunk


STORAGE_DIR.mkdir(parents=True, exist_ok=True)  # Creates storage folder if missing


def get_embeddings():
    return GoogleGenerativeAIEmbeddings(
        model=EMBEDDING_MODEL,  # Selects Gemini embedding model
        google_api_key=API_KEY,  # Authenticates embedding requests
    )


def get_vector_store():
    embeddings = get_embeddings()  # Creates the embedding model

    return Chroma(
        collection_name="advanced_rag_collection",  # Names the vector collection
        embedding_function=embeddings,  # Converts text into vectors
        persist_directory=str(CHROMA_DIR),  # Saves vectors on disk
    )


def build_index(use_contextual_retrieval=True):
    documents = load_pdf_documents()  # Loads all PDF pages

    parent_chunks = create_parent_chunks(documents)  # Creates larger parent chunks

    child_chunks = create_child_chunks(parent_chunks)  # Creates smaller searchable chunks

    parent_store = {}  # Maps parent IDs to larger parent documents

    for parent in parent_chunks:
        parent_store[parent.metadata["parent_id"]] = {
            "content": parent.page_content,  # Stores original parent text
            "metadata": parent.metadata,  # Stores source and page details
        }

    if use_contextual_retrieval:
        print(
            f"Generating context for {len(child_chunks)} chunks "
            "(rate-limited to about 14 Gemini requests per minute)."
        )

    for child in child_chunks:
        if use_contextual_retrieval:
            parent_id = child.metadata["parent_id"]  # Finds the corresponding parent

            parent_text = parent_store[parent_id]["content"]  # Retrieves parent text

            child.page_content = enrich_chunk(
                parent_text,
                child.page_content,
            )  # Enriches child before embedding

    vector_store = get_vector_store()  # Opens persistent Chroma collection

    vector_store.add_documents(
        child_chunks,  # Stores child chunks, not parent chunks
    )

    child_file = STORAGE_DIR / "children.json"  # Persists searchable child chunks for BM25

    with open(child_file, "w", encoding="utf-8") as file:
        json.dump(
            [
                {"content": child.page_content, "metadata": child.metadata}
                for child in child_chunks
            ],
            file,
            ensure_ascii=False,
            indent=2,
        )

    parent_file = STORAGE_DIR / "parents.json"  # Parent documents are stored separately

    with open(parent_file, "w", encoding="utf-8") as file:
        json.dump(parent_store, file, ensure_ascii=False, indent=2)  # Persists parent data

    print(f"Indexed {len(child_chunks)} child chunks")  # Reports indexing result

    return vector_store  # Returns the vector store


def load_parent_store():
    parent_file = STORAGE_DIR / "parents.json"  # Finds the saved parent documents

    if not parent_file.exists():
        raise FileNotFoundError("Parent store not found. Run indexing first.")

    with open(parent_file, "r", encoding="utf-8") as file:
        return json.load(file)  # Loads parents from persistent JSON storage
