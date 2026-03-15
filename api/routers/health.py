from fastapi import APIRouter

router = APIRouter(
    tags=["health"]
)

@router.get("/")
def read_root():
    return {"message": "Welcome to the Campus Information AI API"}

@router.get("/health")
def health_check():
    return {"status": "ok"}
