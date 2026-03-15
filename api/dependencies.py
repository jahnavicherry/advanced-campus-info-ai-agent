"""
dependencies.py

This module manages the instantiation of our RAGOrchestrator singleton.
FastAPI will inject this dependency into our route handlers so we don't
re-initialize the heavy ML models and Vector DB on every API call.
"""

from typing import Optional
from backend.services.rag_service import RAGOrchestrator

# Global instance of the orchestrator
_orchestrator_instance: Optional[RAGOrchestrator] = None

def get_rag_service() -> RAGOrchestrator:
    """
    Returns the singleton instance of the RAG Orchestrator.
    If it hasn't been instantiated yet, it creates it.
    """
    global _orchestrator_instance
    if _orchestrator_instance is None:
        # Initialize the global rag service (Uses default ANITS URL from rag_service params)
        _orchestrator_instance = RAGOrchestrator()
    return _orchestrator_instance
