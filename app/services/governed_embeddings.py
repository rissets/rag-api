"""Subject-owned embeddings through the primary gateway; never a shared inference key."""

import asyncio
import contextvars
import os
import threading
import time
import math
import httpx
from langchain_core.embeddings import Embeddings

principal_context = contextvars.ContextVar("bpbatam_rag_principal", default=None)
_lock = threading.Lock()
_token = ""
_until = 0.0


def service_token():
    global _token, _until
    with _lock:
        if _until > time.time() + 15:
            return _token
        with httpx.Client(trust_env=False, timeout=15) as client:
            response = client.post(
                os.environ["BPBATAM_OIDC_ISSUER"] + "/protocol/openid-connect/token",
                data={
                    "grant_type": "client_credentials",
                    "client_id": os.environ["BPBATAM_RAG_CLIENT_ID"],
                    "client_secret": os.environ["BPBATAM_RAG_CLIENT_SECRET"],
                },
            )
            response.raise_for_status()
            value = response.json()
        _token = value["access_token"]
        _until = time.time() + value["expires_in"]
        return _token


class EmbeddingVector(list):
    """Carry the actual provider space across executor boundaries with the vector."""
    def __init__(self, values, space):
        super().__init__(values)
        self.space = space


class GovernedEmbeddings(Embeddings):
    def credential(self, client):
        principal = principal_context.get()
        if not principal:
            raise RuntimeError("EMBEDDING_PRINCIPAL_REQUIRED")
        # Resolve each operation so entitlement revocation is effective before dispatch.
        response = client.get(
                os.environ["BPBATAM_LIBRECHAT_URL"]
                + "/api/bpbatam/embedding-credential",
                params={"user_id": principal},
                headers={"Authorization": "Bearer " + service_token()},
            )
        if response.status_code != 200:
            raise RuntimeError("EMBEDDING_ENTITLEMENT_DENIED")
        return response.json()

    def embed_documents(self, texts: list[str], space=None, dimensions=None) -> list[list[float]]:
        if not texts:
            return []
        vectors = []
        with httpx.Client(trust_env=False, timeout=180) as client:
            credential = self.credential(client)
            # Bound dense-document batches to the tested GPU capacity, below the 128-item API ceiling.
            for offset in range(0, len(texts), 32):
                batch = texts[offset:offset + 32]
                response = client.post(
                    credential["baseURL"] + "/embeddings",
                    headers={"Authorization": "Bearer " + credential["key"]},
                    json={"model": credential["model"], "input": batch,
                          **({"bpbatam_embedding_space": space,
                              "bpbatam_embedding_dimensions": dimensions} if space else {})},
                )
                if response.status_code != 200:
                    raise RuntimeError("EMBEDDING_GATEWAY_REJECTED")
                data = response.json()
                actual = data.get("bpbatam_embedding_space")
                rows = sorted(data["data"], key=lambda row: row["index"])
                if len(rows) != len(batch) or [r["index"] for r in rows] != list(range(len(batch))):
                    raise RuntimeError("EMBEDDING_RESULT_COUNT_MISMATCH")
                if not actual or (space and actual != space):
                    raise RuntimeError("EMBEDDING_SPACE_MISMATCH")
                space = actual
                for row in rows:
                    value = row["embedding"]
                    if not isinstance(value, list) or not value or any(type(v) not in (float, int) or not math.isfinite(v) for v in value):
                        raise RuntimeError("INVALID_EMBEDDING_VECTOR")
                    vectors.append(EmbeddingVector(value, space))
                    dimensions = len(value)
        return vectors

    def rerank(self, query, documents):
        with httpx.Client(trust_env=False, timeout=60) as client:
            credential = self.credential(client)
            response = client.post(credential["baseURL"] + "/rerank",
                headers={"Authorization": "Bearer " + credential["key"]},
                json={"model": os.environ.get("BPBATAM_RERANK_MODEL", "local-rerank/qwen3"),
                      "query": query, "documents": documents, "return_documents": False})
            response.raise_for_status()
            return response.json()["results"]

    def embed_query(self, text: str) -> list[float]:
        vector = self.embed_documents([text])[0]
        vector.query = text
        return vector

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await asyncio.to_thread(self.embed_documents, texts)

    async def aembed_query(self, text: str) -> list[float]:
        return await asyncio.to_thread(self.embed_query, text)


async def run_with_context(loop, executor, function, *args):
    context = contextvars.copy_context()
    return await loop.run_in_executor(executor, context.run, function, *args)
