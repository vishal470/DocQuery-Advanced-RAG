# DocQuery Advanced RAG

A terminal-based PDF question-answering project for learning Retrieval-Augmented Generation (RAG). It indexes PDF content, retrieves relevant passages, and uses Gemini to generate answers with source citations.

**Suggested GitHub repository name:** `docquery-advanced-rag`

## Full Project Pipeline

### 1. PDF Indexing

```text
                         PDF FILES
                             |
                             v
                  PyMuPDF PDF Loader
                             |
                             v
                     Extracted Pages
                             |
                             v
                      Parent Chunks
                             |
                             v
                      Child Chunks
                             |
                             v
              Optional Contextual Enrichment
                             |
                             v
                 Gemini Context Generation
                             |
                             v
                  Google Embeddings API
                             |
                             v
              +--------------+---------------+
              |                              |
              v                              v
        ChromaDB Vector Store         Local JSON Storage
                                      (children and parents)
```

### 2. Question Answering

```text
                         USER QUESTION
                               |
                               v
                       Query Processing
                     /        |         \
                Rewrite   Multi-query  Decompose
                     \        |         /
                               v
                       Hybrid Retrieval
                      /                 \
             ChromaDB Vector Search     BM25 Search
                      \                 /
                        Merge Results
                             |
                             v
                    Cross-Encoder Reranking
                             |
                             v
                      Parent Retrieval
                             |
                             v
                     Context Construction
                             |
                             v
                       Gemini Answer
                             |
                             v
                     Answer + Citations
```

Query decomposition is available in the code but disabled by default in the terminal app.

## Technologies and Features

- **LangChain:** PDF loading, text splitting, embeddings, and vector-store integration.
- **Gemini:** contextual enrichment, query processing, embeddings, and answer generation.
- **ChromaDB:** persistent vector storage and semantic search.
- **BM25:** keyword-based retrieval.
- **Cross-Encoder:** reranking retrieved chunks.
- Source-file and page citations in generated answers.
- Request pacing and retries for temporary Gemini API errors.

## Requirements

- Python
- A Google Gemini API key
- Internet access for Gemini API calls and the initial Cross-Encoder model download

## Setup on Windows

Run these commands from the project folder in PowerShell:

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

Create a `.env` file in the project root and add your Gemini API key:

```env
GOOGLE_API_KEY=your_google_gemini_api_key
```

Do not commit `.env` or share your API key.

## Add your PDFs

Create a `data` folder in the project root if it does not exist, then put one or more PDF files directly inside it:

```text
project-root/
├── data/
│   ├── document1.pdf
│   └── document2.pdf
├── main.py
└── ...
```

The current loader searches for PDF files directly inside `data/`; it does not scan nested folders.

## Run from the terminal

```powershell
python main.py
```

The menu has two options:

### Option 1 — Index PDF documents

Choose **1** to load the PDFs, split them into chunks, generate embeddings, and save the index. Contextual enrichment is enabled by default, so indexing may take time and use Gemini API quota. The app prints `Document indexing completed.` only after indexing finishes.

Run Option 1 the first time you add PDFs. **Do not choose it repeatedly for the same PDFs.** The current implementation adds chunks to ChromaDB without deduplicating or deleting previous entries, so repeated indexing can create duplicates. If your PDF collection changes, rebuild or replace the existing index deliberately before indexing again.

### Option 2 — Ask a question

After indexing succeeds, choose **2** and enter questions. You can ask multiple questions in the same session; type `exit` to stop.

You do not need to choose Option 1 every time you start the app. ChromaDB and the files in `storage/` persist locally, so choose Option 2 to use an existing index. If you have not indexed PDFs yet, or the local index files are missing, indexing must be completed first.

## Local files and Git

The `.gitignore` excludes:

- `.env` and other local environment files
- `.venv/` and Python cache files
- `data/*.pdf` (your documents)
- `chroma_db/` (the generated vector database)
- `storage/` (generated child and parent JSON data)

These files stay on your computer and are not uploaded to GitHub.

## Project Structure

```text
docquery-advanced-rag/
├── data/                         # Add your PDFs here; not committed
├── chroma_db/                    # Persistent ChromaDB data; not committed
├── storage/                      # Generated children.json / parents.json; not committed
├── src/
│   ├── answer_generator.py       # Builds grounded answers and citations
│   ├── config.py                 # Paths, API key, models, and RAG settings
│   ├── contextual_retrieval.py   # Optional Gemini context enrichment
│   ├── document_processor.py     # PDF loading and parent/child chunking
│   ├── gemini_client.py          # Gemini request pacing and retries
│   ├── hybrid_retriever.py       # ChromaDB vector search and BM25
│   ├── query_processor.py        # Query rewriting and alternatives
│   ├── rag_pipeline.py           # Coordinates retrieval and answer generation
│   ├── reranker.py               # Cross-Encoder reranking
│   └── vector_store.py           # Embeddings, ChromaDB, and indexing
├── .env                          # Your local API key; not committed
├── .gitignore
├── main.py                       # Terminal menu
├── README.md
└── requirements.txt
```
