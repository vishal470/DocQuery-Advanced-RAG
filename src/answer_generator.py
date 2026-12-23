
import json

from src.gemini_client import generate_content


def build_context(documents):
    context_parts = []  # Stores formatted source sections

    source_map = {}  # Maps citation IDs to real document metadata

    for index, document in enumerate(documents, start=1):
        source_id = f"S{index}"  # Creates a reference such as S1

        source_map[source_id] = {
            "source": document.metadata.get("source", "Unknown"),  # Original PDF name
            "page": document.metadata.get("page", "Unknown"),  # Original zero-based page
        }

        context_parts.append(
            f"""
            SOURCE ID: {source_id}
            DOCUMENT: {source_map[source_id]["source"]}
            PAGE: {source_map[source_id]["page"]}

            CONTENT:
            {document.page_content}
            """
        )  # Adds source details and document text to context

    return "\n\n".join(context_parts), source_map  # Returns context and citation mapping


def generate_answer(question, documents):
    context, source_map = build_context(documents)  # Creates context and source lookup

    prompt = f"""
    You are a document question-answering assistant.

    Answer the user's question using only the supplied context.

    Rules:
    1. Do not invent facts.
    2. If the answer is not in the context, say so.
    3. Cite sources using their exact source IDs, such as [S1].
    4. Include citations for important factual claims.

    CONTEXT:
    {context}

    QUESTION:
    {question}

    Return valid JSON:
    {{
        "answer": "Your answer with source citations",
        "citations": ["S1"]
    }}
    """  # Instructs Gemini to ground its response in retrieved documents

    response = generate_content(
        contents=prompt,  # Sends question and retrieved context
        config={
            "response_mime_type": "application/json",  # Requests JSON output
        },
    )

    if not response.text:
        raise ValueError("Gemini returned an empty answer")

    result = json.loads(response.text)  # Parses generated answer JSON

    valid_citations = [
        source_id
        for source_id in result.get("citations", [])
        if source_id in source_map
    ]  # Removes citation IDs that were not supplied to Gemini

    return {
        "answer": result.get("answer", "No answer generated"),  # Returns generated answer
        "citations": [
            {
                "id": source_id,
                **source_map[source_id],
            }
            for source_id in valid_citations
        ],  # Converts citation IDs into actual source references
    }
