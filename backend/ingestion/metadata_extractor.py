"""
metadata_extractor.py

This module provides utilities to extract or enrich metadata for document chunks.
Useful for providing tags, categories, or timestamps to chunks prior to vector storage,
which aids in advanced retrieval filtering.
"""

from typing import List, Dict, Any

try:
    from langchain_core.documents import Document
except ImportError:
    Document = dict

class MetadataExtractor:
    """
    Service for enriching Document objects with structured metadata.
    """

    def __init__(self):
        """
        Initialize the metadata extractor.
        """
        pass

    def enrich_documents(self, documents: List[Document], default_metadata: Dict[str, Any] = None) -> List[Document]:
        """
        Add or update metadata for a list of Document chunks.
        
        Args:
            documents (List[Document]): The chunked documents.
            default_metadata (Dict[str, Any], optional): Key-value pairs to add to all docs.
            
        Returns:
            List[Document]: The enriched Document objects.
        """
        if default_metadata is None:
            default_metadata = {}
            
        for doc in documents:
            # Example: Ensure source is tracked
            if "source" not in doc.metadata:
                doc.metadata["source"] = "unknown"
                
            # Add any default metadata provided
            for key, value in default_metadata.items():
                if key not in doc.metadata:
                    doc.metadata[key] = value
                    
            # Custom extraction logic (e.g., regex to find dates or departments in doc.page_content) could go here
            
        return documents
