"""
retriever.py

This module contains logic for performing basic vector retrieval operations.
It wraps the retriever obtained from our Vector Store and interfaces with the FastAPI layer.
"""

from typing import List, Dict, Any

try:
    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever
except ImportError:
    Document = dict
    BaseRetriever = object

class SearchRetriever:
    """
    A service that executes queries against a VectorStoreRetriever.
    """

    def __init__(self, base_retriever: BaseRetriever):
        """
        Initialize the SearchRetriever.
        
        Args:
            base_retriever (BaseRetriever): A retriever instance (e.g. from FAISS).
        """
        self.retriever = base_retriever

    def get_relevant_documents(self, query: str) -> List[Document]:
        """
        Fetch documents relevant to the query from the vector database.
        
        Args:
            query (str): The search query.
            
        Returns:
            List[Document]: The retrieved documents.
        """
        if getattr(self.retriever, "invoke", None):
            return self.retriever.invoke(query)
        else:
            # Fallback for older LangChain versions
            return self.retriever.get_relevant_documents(query)
            
    # Note: Later, we could add methods to implement filter-based retrieval or MMR search.
