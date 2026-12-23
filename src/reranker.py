
from sentence_transformers import CrossEncoder

from src.config import TOP_K_RERANK


reranker = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)  # Loads a local Cross-Encoder relevance model


def rerank_documents(query, documents):
    if not documents:
        return []  # Avoids scoring an empty result set

    pairs = [
        (query, document.page_content) for document in documents
    ]  # Creates question-document pairs

    scores = reranker.predict(pairs)  # Predicts relevance scores for all pairs

    ranked = sorted(
        zip(documents, scores),
        key=lambda item: float(item[1]),
        reverse=True,
    )  # Sorts documents from highest to lowest relevance

    return [
        document for document, score in ranked[:TOP_K_RERANK]
    ]  # Keeps only the best candidates
