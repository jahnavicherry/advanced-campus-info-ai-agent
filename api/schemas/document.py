from pydantic import BaseModel
from typing import Optional

class IngestionStatusResponse(BaseModel):
    status: str
    message: str
    documents_processed: Optional[int] = None
