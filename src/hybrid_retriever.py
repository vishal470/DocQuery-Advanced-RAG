
import json

from rank_bm25 import BM25Okapi
from langchain_core.documents import Document

from src.config import STORAGE_DIR, TOP_K_BM25, TOP_K_VECTOR
from src.vector_store import get_vector_store


def load_child_documents():
    child_file = STORAGE_DIR / "children.json"  # Locates saved child chunks

    if child_file.exists():
        with open(child_file, "r", encoding="utf-8") as file:
            records = json.load(file)  # Reads saved child records
    else:
        stored = get_vector_store().get()  # Recovers chunks from indexes created before children.json
        contents = stored.get("documents") or []
        metadatas = stored.get("metadatas") or []

        if not contents:
            raise FileNotFoundError("Child chunks not found. Run indexing first.")

        if len(contents) != len(metadatas):
            raise ValueError("Stored child documents and metadata are inconsistent.")

        records = [
            {"content": content, "metadata": metadata or {}}
            for content, metadata in zip(contents, metadatas)
        ]

        with open(child_file, "w", encoding="utf-8") as file:
            json.dump(records, file, ensure_ascii=False, indent=2)

    return [
        Document(
            page_content=item["content"],  # Restores chunk text
            metadata=item["metadata"],  # Restores chunk metadata
        )
        for item in records
    ]


def tokenize(text):
    return text.lower().split()  # Basic tokenization for this learning implementation


def reciprocal_rank_fusion(rankings, k=60):
    scores = {}  # Stores combined ranking score per document

    documents = {}  # Stores the actual Document objects

    for ranking in rankings:
        for rank, document in enumerate(ranking, start=1):
            doc_id = document.metadata["chunk_id"]  # Uses stable chunk ID

            scores[doc_id] = scores.get(doc_id, 0) + (1 / (k + rank))  # Adds RRF contribution

            documents[doc_id] = document  # Keeps the document for final results

    sorted_ids = sorted(scores, key=scores.get, reverse=True)  # Sorts by combined score

    return [documents[doc_id] for doc_id in sorted_ids]  # Returns fused ranking


def hybrid_search(query, query_variations=None):
    vector_store = get_vector_store()  # Opens Chroma vector collection

    child_documents = load_child_documents()  # Loads corpus for BM25

    bm25 = BM25Okapi([
        tokenize(document.page_content) for document in child_documents
    ])  # Builds BM25 index from child text

    queries = query_variations or [query]  # Uses supplied variations or original query

    rankings = []  # Holds separate search rankings

    for search_query in queries:
        vector_results = vector_store.similarity_search(
            search_query,
            k=TOP_K_VECTOR,
        )  # Retrieves semantically similar chunks

        bm25_scores = bm25.get_scores(tokenize(search_query))  # Scores all chunks by keywords

        bm25_indexes = sorted(
            range(len(bm25_scores)),
            key=lambda index: bm25_scores[index],
            reverse=True,
        )[:TOP_K_BM25]  # Selects highest-scoring BM25 results

        bm25_results = [
            child_documents[index] for index in bm25_indexes
        ]  # Converts BM25 indexes into documents

        rankings.append(vector_results)  # Adds vector ranking

        rankings.append(bm25_results)  # Adds keyword ranking

    return reciprocal_rank_fusion(rankings)  # Combines rankings using RRF
