"""OpenAI embeddings client (ARCHITECTURE.md §4 RAG).

Deliberately the native OpenAI endpoint, NOT OpenRouter: embeddings and
generation are independent concerns and we use the best option for each.
"""

from openai import OpenAI

from app.config import get_settings


def _client() -> OpenAI:
    return OpenAI(api_key=get_settings().openai_api_key)


def embed(texts: list[str], *, batch_size: int = 100) -> list[list[float]]:
    """Embed a batch of texts with EMBEDDING_MODEL.

    Batches texts into chunks of batch_size, calls OpenAI embeddings per chunk,
    and concatenates vectors IN INPUT ORDER. Empty input returns [].
    """
    if not texts:
        return []

    s = get_settings()
    client = _client()
    results: list[list[float]] = []

    for start in range(0, len(texts), batch_size):
        chunk = texts[start : start + batch_size]
        resp = client.embeddings.create(input=chunk, model=s.embedding_model)
        results.extend(item.embedding for item in resp.data)

    return results
