from typing import List

from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain_core.documents import Document


def load_pdf_documents(file_path: str) -> List[Document]:
    """Load documents from a PDF file using PyPDFLoader."""
    loader = PyPDFLoader(file_path)
    return loader.load()


def load_text_documents(file_path: str, encoding: str = "utf-8") -> List[Document]:
    """Load documents from a text file using TextLoader."""
    loader = TextLoader(file_path, encoding=encoding)
    return loader.load()
