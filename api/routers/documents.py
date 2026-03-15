from fastapi import APIRouter, Depends, HTTPException
from api.schemas.document import IngestionStatusResponse
from api.dependencies import get_rag_service
from backend.services.rag_service import RAGOrchestrator
import traceback

router = APIRouter(
    prefix="/documents",
    tags=["documents"]
)

@router.post("/ingest", response_model=IngestionStatusResponse)
def trigger_ingestion(rag_service: RAGOrchestrator = Depends(get_rag_service)):
    """
    Triggers the end-to-end data ingestion pipeline.
    This reads PDFs from the local directory and scrapes the college URL,
    then chunks and saves everything into the vector database.
    """
    try:
        rag_service.run_ingestion_pipeline()
        return IngestionStatusResponse(
            status="success",
            message="Data successfully ingested and indexed into FAISS."
        )
    except Exception as e:
        print(f"Ingestion failed: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))
