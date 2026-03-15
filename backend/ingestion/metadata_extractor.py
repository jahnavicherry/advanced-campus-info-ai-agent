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
            # 1. Source file name
            source_path = doc.metadata.get("source", "unknown")
            file_name = source_path.replace("\\", "/").split("/")[-1] if source_path != "unknown" else "unknown"
            doc.metadata["source_file_name"] = file_name
            
            # 2. Page number (PyPDFLoader usually adds 'page' to metadata)
            if "page" in doc.metadata:
                # Add 1 since PyPDFLoader page numbers are 0-indexed usually,
                # but we'll just store whatever is there as standard practice
                doc.metadata["page_number"] = doc.metadata["page"]
            else:
                doc.metadata["page_number"] = "unknown"
                
            # 3. Document type
            if file_name.lower().endswith(".pdf"):
                doc.metadata["document_type"] = "pdf"
            else:
                # Default fallback 
                doc.metadata["document_type"] = "unknown"
                
            # Add any default metadata provided
            for key, value in default_metadata.items():
                if key not in doc.metadata:
                    doc.metadata[key] = value
                    
        return documents
