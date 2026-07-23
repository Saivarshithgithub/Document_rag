import sys
from qdrant_client import QdrantClient
from qdrant_client.models import (
    VectorParams, Distance, SparseVectorParams, SparseIndexParams, Modifier,
)
from config import settings
from config.logger import setup_logging, get_logger

setup_logging()
logger = get_logger("init_qdrant")


def _build_configs():
    dense_config = {
        settings.qdrant_dense_vector_name: VectorParams(
            size=settings.qdrant_vector_size,
            distance=Distance[settings.qdrant_vector_distance.upper()],
        )
    }
    # Modifier.IDF is what makes this BM25 vs raw TF: Qdrant computes IDF from
    # the corpus at query time and multiplies it into the dot product.
    sparse_config = {
        settings.qdrant_sparse_vector_name: SparseVectorParams(
            modifier=Modifier.IDF,
            index=SparseIndexParams(on_disk=False),
        )
    }
    return dense_config, sparse_config


def _has_expected_schema(client: QdrantClient, name: str) -> bool:
    info = client.get_collection(name)
    vectors = info.config.params.vectors
    # In qdrant-client 1.11, `vectors` is either a VectorParams (unnamed, legacy)
    # or a Dict[str, VectorParams] (named). Hybrid requires named + sparse.
    has_named_dense = isinstance(vectors, dict) and settings.qdrant_dense_vector_name in vectors
    has_sparse = bool(getattr(info.config.params, "sparse_vectors", None))
    return has_named_dense and has_sparse


def init_collection():
    try:
        client = QdrantClient(
            host=settings.qdrant_host,
            port=settings.qdrant_port,
            api_key=settings.qdrant_api_key,
            https=False,
        )
        name = settings.qdrant_collection
        dense_config, sparse_config = _build_configs()

        if client.collection_exists(name):
            if _has_expected_schema(client, name):
                logger.info(f"Collection {name} already has expected hybrid schema; nothing to do.")
                return
            if not settings.qdrant_allow_recreate:
                logger.error(
                    "Collection %s exists but lacks named dense+sparse vectors "
                    "required for hybrid search. Refusing to recreate implicitly. "
                    "Set QDRANT_ALLOW_RECREATE=true to drop and rebuild (all "
                    "existing points will be lost; the CronJob will re-ingest).",
                    name,
                )
                sys.exit(1)
            logger.warning(f"QDRANT_ALLOW_RECREATE=true - dropping legacy collection {name}")
            client.delete_collection(name)

        logger.info(f"Creating hybrid collection: {name}")
        client.create_collection(
            collection_name=name,
            vectors_config=dense_config,
            sparse_vectors_config=sparse_config,
        )
        logger.info("Collection initialized successfully.")

    except Exception as e:
        logger.error(f"Failed to initialize Qdrant: {e}")
        sys.exit(1)


if __name__ == "__main__":
    init_collection()
