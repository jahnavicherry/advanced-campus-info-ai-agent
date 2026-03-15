"""
pdf_loader.py

This module contains utilities to load PDF documents from the raw source folder.
We use Langchain's document loaders (e.g. PyPDFLoader or PyMuPDFLoader) under the hood.
"""

from typing import List
import os

try:
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_core.documents import Document
except ImportError:
    # Dummy fallbacks for typing without installed dependencies
    PyPDFLoader = None
    Document = dict

class PDFLoader:
    """
    A service class that handles the ingestion of PDF files.
    """
    def __init__(self, raw_data_dir: str):
        """
        Initialize the PDF loader.
        
        Args:
            raw_data_dir (str): The folder containing raw PDF documents.
        """
        self.raw_data_dir = raw_data_dir

    def load_document(self, file_path: str) -> List[Document]:
        """
        Loads a single PDF document.
        
        Args:
            file_path (str): The absolute path to the PDF file.
        
        Returns:
            List[Document]: A list of LangChain Document objects.
        """
        if PyPDFLoader is None:
            raise ImportError("Please install langchain-community and pypdf to use PDFLoader.")

        if not os.path.exists(file_path):
            raise FileNotFoundError(f"File not found: {file_path}")

        loader = PyPDFLoader(file_path)
        return loader.load()

    def load_all_documents(self) -> List[Document]:
        """
        Loads all PDF documents from the raw_data_dir.
        
        Returns:
            List[Document]: A list containing all pages from all PDFs.
        """
        all_docs = []
        if not os.path.isdir(self.raw_data_dir):
            return all_docs
            
        for file in os.listdir(self.raw_data_dir):
            if file.lower().endswith(".pdf"):
                file_path = os.path.join(self.raw_data_dir, file)
                all_docs.extend(self.load_document(file_path))
                
        return all_docs
