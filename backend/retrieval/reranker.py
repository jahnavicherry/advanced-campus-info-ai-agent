"""
reranker.py

This module applies an optional secondary stage of retrieval,
reranking the initially retrieved documents using a cross-encoder model to improve accuracy.
"""

from typing import List

try:
    from langchain_core.documents import Document
except ImportError:
    Document = dict

class DocumentReranker:
    """
    Service class to rerank retrieved documents to ensure the most highly-relevant
    documents are passed to the LLM context.
    """

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
        """
        Initialize the reranker.
        
        Args:
            model_name (str): The cross-encoder model used for reranking.
        """
        self.model_name = model_name
        self.model = None

    def _load_model(self):
        """
        Lazy-loads the cross-encoder model.
        """
        try:
            from sentence_transformers import CrossEncoder
        except ImportError:
            raise ImportError("Please install sentence-transformers to use DocumentReranker.")
            
        if self.model is None:
            self.model = CrossEncoder(self.model_name)

    def rerank(self, query: str, documents: List[Document], top_k: int = 3) -> List[Document]:
        """
        Rerank a list of documents based on a query.
        
        Args:
            query (str): The user's original question.
            documents (List[Document]): The documents retrieved by the base retriever.
            top_k (int): Number of documents to return after reranking.
            
        Returns:
            List[Document]: The reranked documents.
        """
        if not documents:
            return documents
            
        self._load_model()
        
        # Prepare inputs for cross encoder: pairs of (query, document_text)
        pairs = [[query, doc.page_content] for doc in documents]
        
        # Get relevance scores
        scores = self.model.predict(pairs)
        
        # Zip documents with their scores and sort descending
        doc_score_pairs = list(zip(documents, scores))
        sorted_docs = sorted(doc_score_pairs, key=lambda x: x[1], reverse=True)
        
        # Return top_k documents
        return [doc for doc, score in sorted_docs[:top_k]]
