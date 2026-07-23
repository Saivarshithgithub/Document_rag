"""
API routes for the Embedding Service.
"""

from typing import List, Optional
from pydantic import BaseModel, Field
from fastapi import HTTPException, APIRouter
from qdrant_client import QdrantClient
from qdrant_client.models import Prefetch, FusionQuery, Fusion, SparseVector
from models.model import embedding_model
from models.sparse_model import sparse_embedding_model
from config import settings
from config.logger import get_logger

client = QdrantClient(
    host=settings.qdrant_host,
    port=settings.qdrant_port,
    api_key=settings.qdrant_api_key,
    https=False,
)

logger = get_logger("EmbeddingService")

router = APIRouter()

class SearchRequest(BaseModel):
    text: str = Field(
        ...,
        example="What is semantic vector search?",
        description="The plain text question string to be converted into an embedding and searched."
    )
    top_k: int = Field(
        default=3,
        description="The maximum number of matching results to return."
    )
    min_score: float = Field(
        default=0.0,
        description="Minimum similarity score. In hybrid mode, applied to the dense (semantic) branch only; the sparse branch is unfiltered and RRF weights it."
    )

class SearchMetadata(BaseModel):
    text: Optional[str] = Field(None, description="The matching text snippet retrieved from Qdrant.")
    file_source: Optional[str] = Field(None, description="The file path or name where the text originated.")
    chunk_index: Optional[int] = Field(None, description="The index of the chunk within the source document.")
    chunk_strategy: Optional[str] = Field(None, description="The strategy used to chunk the document.")

class SearchResultItem(BaseModel):
    score: float = Field(..., description="RRF fused score. NOT comparable to cosine similarity; range is roughly [0, 0.05].")
    metadata: SearchMetadata = Field(..., description="Metadata associated with the retrieved vector.")

class SearchResponse(BaseModel):
    status: str = Field(..., example="success")
    results: List[SearchResultItem]


@router.get(
    "/health",
    summary="Check Service Health",
    description="Liveness and readiness probe endpoint to ensure the embedding service is operational."
)
async def health_check():
    return {"status": "ok", "service": "embedding-svc"}


@router.post(
    "/search-knowledge-base",
    response_model=SearchResponse,
    summary="Search Knowledge Base (Hybrid: dense + BM25 with RRF fusion)",
    description=(
        "Hybrid vector search against the knowledge base - called by orchestrator-svc. "
        "Dense (nomic-embed) and sparse (BM25) branches are fetched independently and "
        "fused server-side via Reciprocal Rank Fusion. min_score is applied to the "
        "dense branch only (semantic cutoff); RRF fused scores are not comparable to "
        "cosine similarity."
    ),
)
async def search_knowledge_base(request: SearchRequest):
    try:
        if not request.text or not request.text.strip():
            raise ValueError("Query text is required")

        dense_vec = embedding_model.encode([request.text])[0].tolist()
        sparse_q = sparse_embedding_model.encode_query(request.text)
        sparse_vec = SparseVector(
            indices=sparse_q.indices.tolist(),
            values=sparse_q.values.tolist(),
        )

        # Over-fetch per branch so RRF has enough candidate diversity to rerank.
        # Floor of 20 protects tiny top_k requests from starving fusion.
        prefetch_limit = max(request.top_k * 4, 20)

        resp = client.query_points(
            collection_name=settings.qdrant_collection,
            prefetch=[
                Prefetch(
                    query=dense_vec,
                    using=settings.qdrant_dense_vector_name,
                    limit=prefetch_limit,
                    score_threshold=request.min_score,  # dense-branch semantic cutoff
                ),
                Prefetch(
                    query=sparse_vec,
                    using=settings.qdrant_sparse_vector_name,
                    limit=prefetch_limit,
                ),
            ],
            query=FusionQuery(fusion=Fusion.RRF),
            limit=request.top_k,
            with_payload=True,
        )

        hits = resp.points if hasattr(resp, "points") else resp

        results = []
        for sp in hits:
            p = sp.payload or {}
            results.append({
                "score": sp.score,
                "metadata": {
                    "text":           p.get("text"),
                    "file_source":    p.get("file_source"),
                    "chunk_index":    p.get("chunk_index"),
                    "chunk_strategy": p.get("chunk_strategy"),
                }
            })

        logger.info("HybridSearch: top_k=%d | min_score(dense)=%.2f | hits=%d | top_rrf=%.4f",
                    request.top_k, request.min_score, len(results),
                    results[0]["score"] if results else 0.0)

        return {"status": "success", "results": results}

    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Search error: {str(e)}")
        raise HTTPException(status_code=500, detail="Knowledge base search failed")
