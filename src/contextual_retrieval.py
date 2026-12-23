
from src.gemini_client import generate_content


def add_context_to_chunk(full_document, chunk_text):
    prompt = f"""
    Explain the context of this text chunk in one or two sentences.

    Use only information supported by the document.
    Do not answer questions or add new facts.

    DOCUMENT:
    {full_document}

    CHUNK:
    {chunk_text}

    Return only the contextual description.
    """  # Gives Gemini the complete document and the current chunk

    response = generate_content(prompt)

    context = response.text.strip() if response.text else ""  # Handles an empty response safely

    return context  # Returns the generated contextual description


def enrich_chunk(full_document, chunk_text):
    context = add_context_to_chunk(full_document, chunk_text)  # Generates chunk-specific context

    if not context:
        return chunk_text  # Uses original text if contextual generation fails

    return f"Context: {context}\n\nChunk: {chunk_text}"  # Adds context without deleting original text
