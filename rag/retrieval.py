from qdrant_client import models
from config import COLLECTION_NAME, EMBEDDING_MODEL_NAME
from rag.ingest import get_qdrant_client


def search_context(question, top_k=3):
    client = get_qdrant_client()

    search_result = client.query_points(
        collection_name=COLLECTION_NAME,
        query=models.Document(
            text=question,
            model=EMBEDDING_MODEL_NAME
        ),
        limit=top_k
    ).points

    contexts = []

    for point in search_result:
        contexts.append({
            "text": point.payload["text"],
            "source": point.payload.get("source", "document"),
            "score": point.score
        })

    return contexts