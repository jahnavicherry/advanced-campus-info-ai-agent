from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from api.routers import health, documents, chat

def create_app() -> FastAPI:
    """
    Factory function to create and configure the FastAPI application.
    """
    app = FastAPI(
        title="Campus Information AI Agent API",
        description="RAG backend API for answering queries regarding college information.",
        version="1.0.0"
    )

    # Allow Streamlit UI (or any frontend) to communicate with this backend
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"], # In production, restrict this to your frontend URL
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Register Routers
    app.include_router(health.router)
    app.include_router(documents.router)
    app.include_router(chat.router)

    return app

# The instance that uvicorn runs
app = create_app()
