from fastapi import APIRouter, Depends, HTTPException
from api.schemas.chat import ChatRequest, ChatResponse
from api.dependencies import get_rag_service
from backend.services.rag_service import RAGOrchestrator
import traceback

router = APIRouter(
    prefix="/chat",
    tags=["chat"]
)

@router.post("/query", response_model=ChatResponse)
def process_query(request: ChatRequest, rag_service: RAGOrchestrator = Depends(get_rag_service)):
    """
    Receives a question from the user, retrieves context from the FAISS db,
    and returns a synthesized AI answer.
    """
    try:
        if not request.question.strip():
            raise HTTPException(status_code=400, detail="Question cannot be empty.")
            
        answer = rag_service.query(request.question)
        
        return ChatResponse(answer=answer)
    except Exception as e:
        print(f"Query failed: {traceback.format_exc()}")
        raise HTTPException(status_code=500, detail=str(e))
