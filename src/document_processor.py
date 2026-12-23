from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from src.config import (
    DATA_DIR,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    PARENT_CHUNK_SIZE,
    PARENT_CHUNK_OVERLAP,
)

def load_pdf_documents():
    documents = []  # Stores pages extracted from all PDFs

    pdf_files = list(DATA_DIR.glob("*.pdf"))  # Finds all PDF files in data/

    if not pdf_files:
        raise FileNotFoundError("No PDF files found inside the data folder")


    for pdf_path in pdf_files:

        pdf_loader = PyMuPDFLoader(str(pdf_path))

        pages = pdf_loader.load()


        documents.extend(pages)
 
    return documents


def create_parent_chunks(documents):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=PARENT_CHUNK_SIZE,  # Maximum parent chunk length in characters
        chunk_overlap=PARENT_CHUNK_OVERLAP,  # Preserves context between parent chunks
        separators=["\n\n", "\n", ". ", " ", ""],  # Tries natural boundaries first
        length_function=len,  # Measures chunk length using characters,
    )

    parent_chunks = splitter.split_documents(documents)

    for index, parent in enumerate(parent_chunks):
        parent.metadata["parent_id"] = f"parent_{index}"  # Gives every parent a stable ID

    return parent_chunks  # Returns larger parent documents



def create_child_chunks(parent_chunks):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
        length_function=len,
    )

    child_chunks = []

    for parent in parent_chunks:
        children = splitter.split_documents([parent])

        for child_index, child in enumerate(children):
            parent_id = parent.metadata["parent_id"]

            child.metadata["parent_id"] = parent_id
            child.metadata["chunk_id"] = f"{parent_id}_child_{child_index}"

            child.metadata["source"] = parent.metadata["source"]
            child.metadata["page"] = parent.metadata["page"]

        child_chunks.extend(children)

    return child_chunks
