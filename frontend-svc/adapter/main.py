from fastapi import FastAPI
from api import router
from logger import logger

app = FastAPI(title="Document RAG Adapter")

app.include_router(router)

@app.get("/health")
async def health():
    return {"status": "ok"}

logger.info("Document RAG Adapter initialized successfully.")