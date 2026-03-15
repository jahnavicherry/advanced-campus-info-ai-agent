"""
faiss_store.py

This module is responsible for managing the FAISS vector database.
It handles adding documents, saving the index to disk, and loading it back.
"""

import os
from typing import List

try:
    from langchain_community.vectorstores import FAISS
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
except ImportError:
    FAISS = None
    Document = dict
    Embeddings = object

class FAISSStore:
    """
    Service class to interact with a FAISS vector database.
    """

    def __init__(self, persist_dir: str, embedding_model: Embeddings):
        """
        Initialize the FAISS store manager.
        
        Args:
            persist_dir (str): The directory where the FAISS index is saved.
            embedding_model (Embeddings): The LangChain embeddings object used for encoding.
        """
        self.persist_dir = persist_dir
        self.embedding_model = embedding_model
        self.vector_store = None

    def initialize_store(self, documents: List[Document]):
        """
        Create a new FAISS vector database from a list of documents.
        
        Args:
            documents (List[Document]): The chunked and enriched documents.
        """
        if FAISS is None:
            raise ImportError("Please install langchain-community and faiss-cpu.")
            
        self.vector_store = FAISS.from_documents(documents, self.embedding_model)

    def save_local(self):
        """
        Persist the FAISS index to disk.
        """
        if self.vector_store is None:
            raise ValueError("Vector store is not initialized. Cannot save.")
        
        os.makedirs(self.persist_dir, exist_ok=True)
        self.vector_store.save_local(self.persist_dir)

    def load_local(self):
        """
        Load an existing FAISS index from disk.
        """
        if FAISS is None:
            raise ImportError("Please install langchain-community and faiss-cpu.")
            
        if not os.path.exists(os.path.join(self.persist_dir, "index.faiss")):
            raise FileNotFoundError(f"No FAISS index found in {self.persist_dir}")
            
        # allow_dangerous_deserialization is required in newer LangChain versions to load Pickle files.
        self.vector_store = FAISS.load_local(
            self.persist_dir, 
            self.embedding_model,
            allow_dangerous_deserialization=True
        )

    def get_retriever(self, k: int = 4):
        """
        Return an instance of a LangChain base retriever.
        
        Args:
            k (int): Number of documents to return during retrieval.
            
        Returns:
            VectorStoreRetriever: A retriever tied to the FAISS index.
        """
        if self.vector_store is None:
            raise ValueError("Vector store is not loaded. Please call load_local() first.")
            
        return self.vector_store.as_retriever(search_kwargs={"k": k})
