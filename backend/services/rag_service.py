"""
rag_service.py

This module is the highest-level orchestrator in the backend. 
It combines Ingestion, Embedding, Vector Store, and Generation logic
so that the API layer (FastAPI) only needs to interact with this single service interface.
"""

from typing import List

# These imports will fail if dependencies aren't installed, 
# but they represent the correct relative structuring.

from backend.ingestion.pdf_loader import PDFLoader
from backend.ingestion.chunking import DocumentChunker
from backend.embeddings.embedding_service import EmbeddingService
from backend.vector_store.faiss_store import FAISSStore
from backend.llm.qa_chain import QAChainService
# You could optionally import reranking logic here

class RAGOrchestrator:
    """
    Facade class for all core backend activities.
    """
    
    def __init__(self, 
                 raw_data_dir: str = "data/raw_docs", 
                 persist_dir: str = "data/processed_docs",
                 llm_model = None):
        """
        Initialize the overarching orchestration service for the Campus AI Agent.
        
        Args:
            raw_data_dir (str): Location of raw PDFs.
            persist_dir (str): Location for FAISS local saves.
            llm_model (BaseLanguageModel): The initiated LLM to use.
        """
        self.raw_data_dir = raw_data_dir
        self.persist_dir = persist_dir
        self.llm = llm_model
        
        # Initialize internal sub-services
        self.loader = PDFLoader(self.raw_data_dir)
        self.chunker = DocumentChunker()
        self.embed_service = EmbeddingService()
        self.store = FAISSStore(self.persist_dir, self.embed_service.get_embeddings_model())

    def run_ingestion_pipeline(self):
        """
        Execute the end-to-end ingestion pipeline:
        Load PDFs -> Chunk -> Generate Embeddings -> Save to DB
        """
        print("Starting Data Ingestion...")
        # 1. Load documents
        raw_docs = self.loader.load_all_documents()
        
        # 2. Chunk documents
        chunks = self.chunker.chunk_documents(raw_docs)
        
        # Optional: Enrich metadata here using MetadataExtractor
        
        # 3. Add to DataStore and save
        self.store.initialize_store(chunks)
        self.store.save_local()
        print(f"Successfully processed and embedded {len(chunks)} document chunks.")

    def query(self, user_question: str) -> str:
        """
        Execute an end-to-end RAG query:
        Retrieve relevant context -> Generate Answer.
        
        Args:
            user_question (str): The query from the user.
            
        Returns:
            str: The intelligent response.
        """
        # Ensure index is loaded
        try:
            self.store.load_local()
        except FileNotFoundError:
            return "Server Error: No vector database found. Please run the ingestion pipeline first."
            
        # Get retriever instance
        retriever = self.store.get_retriever(k=4)
        
        # (Optional: Add Reranker logic here)
        
        if self.llm is None:
            # Fallback if no LLM is provided: just return retrieved docs for debugging
            base_retrieved = getattr(retriever, "invoke", retriever.get_relevant_documents)(user_question)
            return f"LLM not configured. Retrieved {len(base_retrieved)} documents based on search similarity."
        
        # Run standard LangChain pipeline
        qa_chain = QAChainService(llm=self.llm, retriever=retriever)
        return qa_chain.answer_question(user_question)
