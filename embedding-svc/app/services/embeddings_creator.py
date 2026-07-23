import time
from pypdf import PdfReader
from qdrant_client import QdrantClient
from qdrant_client.models import PointStruct, SparseVector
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

logger = get_logger("Embedding-service")


def chunk_text(text: str, chunk_size: int, overlap: int):
    """Split text into overlapping chunks."""
    if chunk_size <= overlap:
        raise ValueError(f"chunk_size ({chunk_size}) must exceed overlap ({overlap})")
    chunks = []
    for i in range(0, len(text), chunk_size - overlap):
        chunks.append(text[i:i + chunk_size])
    return chunks


def _to_sparse_vector(sparse_embedding) -> SparseVector:
    """fastembed returns numpy arrays; Qdrant client wants Python lists."""
    return SparseVector(
        indices=sparse_embedding.indices.tolist(),
        values=sparse_embedding.values.tolist(),
    )


def create_embeddings(full_path, file_name):
    """Extract text from PDF, chunk it, embed (dense + sparse), and upsert into Qdrant."""
    try:
        start_time = time.time()

        reader = PdfReader(full_path)
        logger.info(f"Reading PDF: {file_name}")

        raw_text = ""
        for page in reader.pages:
            raw_text += page.extract_text() + "\n"
        logger.info(f"PDF extraction completed in {time.time() - start_time:.2f}s")

        if not raw_text.strip():
            logger.warning(f"No text found in {file_name}.")
            return False

        start_chunking = time.time()
        chunk_texts = chunk_text(raw_text, settings.chunk_size, settings.chunk_overlap)
        logger.info(f"Created {len(chunk_texts)} chunks (size={settings.chunk_size}, "
                    f"overlap={settings.chunk_overlap}) in {time.time() - start_chunking:.2f}s")

        start_upsert = time.time()
        logger.info(f"Encoding {len(chunk_texts)} chunks (dense + sparse)...")
        dense_vectors = embedding_model.encode(chunk_texts).tolist()
        sparse_vectors = sparse_embedding_model.encode_documents(chunk_texts)

        dense_name = settings.qdrant_dense_vector_name
        sparse_name = settings.qdrant_sparse_vector_name

        points = [
            PointStruct(
                id=int(time.time_ns() + j),
                vector={
                    dense_name: dense_vectors[j],
                    sparse_name: _to_sparse_vector(sparse_vectors[j]),
                },
                payload={
                    "text": chunk_texts[j],
                    "chunk_index": j,
                    "file_source": file_name,
                },
            )
            for j in range(len(chunk_texts))
        ]

        batch_size = 500
        for i in range(0, len(points), batch_size):
            batch = points[i:i + batch_size]
            client.upsert(collection_name=settings.qdrant_collection, points=batch)
            logger.info(f"Upserted batch {i // batch_size + 1} ({len(batch)} points)")

        logger.info(f"Successfully upserted a total of {len(points)} points in {time.time() - start_upsert:.2f}s")
        logger.info(f"Total processing time: {time.time() - start_time:.2f}s")
        return True

    except Exception as e:
        logger.error(f"Error processing {file_name}: {str(e)}")
        return False
