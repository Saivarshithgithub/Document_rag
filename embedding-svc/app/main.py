"""
Embedding Service - Main entry point.
Handles document embedding and vector storage via Qdrant.
"""
import os
from fastapi import FastAPI
from api.routes import router
from config import settings
from config.logger import setup_logging, get_logger

app = FastAPI(
    title="Document RAG Embedding Service",
    description="Generates and stores document embeddings in Qdrant",
    version="1.0.0",
)

app.include_router(router, prefix="/api/v1")

setup_logging()
logger = get_logger("Embedding-service")


@app.on_event("startup")
async def startup_event():
    """Triggered when Uvicorn starts the app."""
    os.makedirs(settings.input_path, exist_ok=True)
    os.makedirs(settings.processed_path, exist_ok=True)

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
    
