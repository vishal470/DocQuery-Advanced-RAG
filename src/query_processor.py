
import json

from src.config import MAX_QUERY_VARIATIONS
from src.gemini_client import generate_content


def generate_json(prompt):
    response = generate_content(
        contents=prompt,  # Sends the requested task
        config={
            "response_mime_type": "application/json",  # Requests JSON response
        },
    )

    if not response.text:
        raise ValueError("Gemini returned an empty response")

    return json.loads(response.text)  # Converts JSON response into Python data


def rewrite_query(question, conversation_history=""):
    prompt = f"""
    Rewrite the user question as a clear standalone search query.

    Preserve the original meaning.
    Do not invent missing details.

    Conversation:
    {conversation_history}

    Question:
    {question}

    Return JSON:
    {{"rewritten_query": "..." }}
    """  # Gives Gemini conversational context for rewriting

    result = generate_json(prompt)  # Gets structured JSON from Gemini

    return result.get("rewritten_query", question)  # Falls back to original question


def generate_multiple_queries(question):
    prompt = f"""
    Generate {MAX_QUERY_VARIATIONS} different search queries
    that preserve the meaning of the user's question.

    Return JSON:
    {{"queries": ["query 1", "query 2", "query 3"]}}

    User question:
    {question}
    """  # Requests alternative phrasings for better retrieval recall

    result = generate_json(prompt)  # Parses generated alternatives

    queries = result.get("queries", [])  # Extracts query list

    return [question] + queries[:MAX_QUERY_VARIATIONS]  # Keeps original question too


def decompose_query(question):
    prompt = f"""
    Break this complex question into smaller independent questions.

    If it is already simple, return it unchanged as one question.

    Return JSON:
    {{"sub_questions": ["question 1", "question 2"]}}

    Question:
    {question}
    """  # Asks Gemini to identify independent information requirements

    result = generate_json(prompt)  # Gets decomposed questions

    questions = result.get("sub_questions", [])  # Extracts sub-questions

    return questions if questions else [question]  # Falls back if Gemini returns nothing
