
from src.vector_store import build_index, get_vector_store

from src.rag_pipeline import run_rag


def main():
    print("\n===== ADVANCED RAG APPLICATION =====")

    print("\n1. Index PDF documents")
    print("2. Ask a question")

    choice = input("\nSelect an option: ").strip()  # Reads user's menu selection

    if choice == "1":
        build_index(
            use_contextual_retrieval=True,
        )  # Loads, processes, enriches and indexes PDF documents

        print("\nDocument indexing completed.")

    elif choice == "2":
        get_vector_store()  # Checks that the configured Chroma collection can be opened

        print("\nAsk questions about your indexed PDFs.")
        print("Type 'exit' to stop.")

        while True:
            question = input("\nYour question: ").strip()  # Reads the user's question

            if question.lower() == "exit":
                break  # Stops the question-answering loop

            if not question:
                continue  # Ignores empty input

            try:
                result = run_rag(
                    question=question,  # Passes original question
                    use_rewriting=True,  # Enables query rewriting
                    use_multi_query=True,  # Enables alternative queries
                    use_decomposition=False,  # Enable for complex multi-part questions
                )

                print("\nANSWER:")
                print(result["answer"])  # Displays Gemini's generated answer

                print("\nCITATIONS:")

                for citation in result["citations"]:
                    print(
                        f"- {citation['source']}, "
                        f"page {int(citation['page']) + 1}"
                    )  # Displays source filename and human-readable page

            except Exception as error:
                print(f"\nAn error occurred: {error}")  # Displays an actionable error

    else:
        print("Invalid selection.")  # Handles unsupported menu choices


if __name__ == "__main__":
    main()  # Runs the application only when this file is executed directly
