
from langchain_core.documents import Document

from src.config import TOP_K_RERANK

from src.query_processor import (
    rewrite_query,
    generate_multiple_queries,
    decompose_query,
)

from src.hybrid_retriever import hybrid_search

from src.reranker import rerank_documents

from src.vector_store import load_parent_store

from src.answer_generator import generate_answer


def retrieve_parent_documents(child_documents):
    parent_store = load_parent_store()  # Loads the saved parent documents

    parents = {}  # Prevents returning the same parent multiple times

    for child in child_documents:
        parent_id = child.metadata.get("parent_id")  # Reads child-to-parent relationship

        if parent_id in parent_store and parent_id not in parents:
            parent_data = parent_store[parent_id]  # Retrieves matching parent record

            parents[parent_id] = Document(
                page_content=parent_data["content"],  # Uses original parent text
                metadata=parent_data["metadata"],  # Preserves source and page information
            )

    return list(parents.values())  # Returns unique parent documents


def run_rag(
    question,
    conversation_history="",
    use_rewriting=True,
    use_multi_query=True,
    use_decomposition=False,
):
    rewritten_question = question  # Starts with original user question

    if use_rewriting:
        rewritten_question = rewrite_query(
            question,
            conversation_history,
        )  # Clarifies conversational questions

    queries = [rewritten_question]  # Starts with the rewritten question

    if use_multi_query:
        queries = generate_multiple_queries(
            rewritten_question,
        )  # Generates alternative phrasings

    if use_decomposition:
        queries.extend(
            decompose_query(rewritten_question)
        )  # Adds smaller questions for complex requests

    queries = list(dict.fromkeys(queries))  # Removes duplicate query strings

    child_results = hybrid_search(
        rewritten_question,
        query_variations=queries,
    )  # Combines semantic and keyword retrieval

    reranked_children = rerank_documents(
        rewritten_question,
        child_results,
    )  # Ranks candidate child chunks by relevance

    parent_documents = retrieve_parent_documents(
        reranked_children,
    )  # Expands relevant child chunks into parent context

    final_documents = parent_documents[:TOP_K_RERANK]  # Limits final context size

    if not final_documents:
        return {
            "answer": "I could not find relevant information in the indexed documents.",
            "citations": [],
        }  # Stops if retrieval finds no usable documents

    return generate_answer(
        question=question,
        documents=final_documents,
    )  # Generates a grounded answer with citations
