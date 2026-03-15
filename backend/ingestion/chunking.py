"""
chunking.py

This module handles the splitting of large documents into smaller, manageable chunks 
for embedding generation.
It wraps Langchain's text splitters (e.g., RecursiveCharacterTextSplitter).
"""

from typing import List

try:
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
except ImportError:
    RecursiveCharacterTextSplitter = None
    Document = dict

class DocumentChunker:
    """
    Service class responsible for splitting documents into chunks.
    """

    def __init__(self, chunk_size: int = 1000, chunk_overlap: int = 200):
        """
        Initialize the DocumenChunker.
        
        Args:
            chunk_size (int): The maximum size of each chunk.
            chunk_overlap (int): The overlap between consecutive chunks to preserve context.
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap

        if RecursiveCharacterTextSplitter is not None:
            self.splitter = RecursiveCharacterTextSplitter(
                chunk_size=self.chunk_size,
                chunk_overlap=self.chunk_overlap,
                separators=["\n\n", "\n", " ", ""]
            )
        else:
            self.splitter = None

    def chunk_documents(self, documents: List[Document]) -> List[Document]:
        """
        Splits a list of Document objects into chunks.
        
        Args:
            documents (List[Document]): The raw, loaded documents.
            
        Returns:
            List[Document]: A list of chunked Document objects.
        """
        if self.splitter is None:
            raise ImportError("Please install langchain-text-splitters.")
            
        if not documents:
            return []
            
        return self.splitter.split_documents(documents)
