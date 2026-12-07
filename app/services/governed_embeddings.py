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
delegation_context = contextvars.ContextVar("bpbatam_rag_delegation", default=None)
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
    def credential(self, client, *, capability="embedding"):
        principal = principal_context.get()
        if not principal:
            raise RuntimeError("EMBEDDING_PRINCIPAL_REQUIRED")
        params = {"user_id": principal}
        if capability == "rerank":
            params["capability"] = capability
            if model := os.environ.get("BPBATAM_RERANK_MODEL", "").strip():
                params["model"] = model
        headers = {"Authorization": "Bearer " + service_token()}
        if delegation := delegation_context.get():
            headers["X-Embedding-Delegation"] = delegation
        # Resolve each operation so entitlement revocation is effective before dispatch.
        response = client.get(
                os.environ["BPBATAM_LIBRECHAT_URL"]
                + "/api/bpbatam/embedding-credential",
                params=params,
                headers=headers,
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
            # The CP-managed DGX adapter accepts at most 16 items per embedding request.
            batch_size = 16 if credential["model"] == "local-embed/media-embed" else 32
            for offset in range(0, len(texts), batch_size):
                batch = texts[offset:offset + batch_size]
                response = client.post(
                    credential["baseURL"] + "/embeddings",
                    headers={"Authorization": "Bearer " + credential["key"]},
                    json={"model": credential["model"], "input": batch,
                          **({"bpbatam_embedding_space": space} if space is not None else {}),
                          **({"bpbatam_embedding_dimensions": dimensions} if dimensions is not None else {})},
                )
                if response.status_code == 409:
                    error = response.json().get("error", {})
                    if error.get("code") in {"EMBEDDING_SPACE_MISMATCH", "EMBEDDING_SPACE_NOT_CONFIGURED"}:
                        raise RuntimeError("EMBEDDING_SPACE_MISMATCH")
                if response.status_code != 200:
                    raise RuntimeError("EMBEDDING_GATEWAY_REJECTED")
                data = response.json()
                actual = data.get("bpbatam_embedding_space")
                actual_dimensions = data.get("bpbatam_embedding_dimensions")
                if type(actual_dimensions) is not int or not 1 <= actual_dimensions <= 65536 or (
                    dimensions is not None and actual_dimensions != dimensions
                ):
                    raise RuntimeError("EMBEDDING_DIMENSIONS_MISMATCH")
                rows = sorted(data["data"], key=lambda row: row["index"])
                if len(rows) != len(batch) or [r["index"] for r in rows] != list(range(len(batch))):
                    raise RuntimeError("EMBEDDING_RESULT_COUNT_MISMATCH")
                if not isinstance(actual, str) or not actual or (space is not None and actual != space):
                    raise RuntimeError("EMBEDDING_SPACE_MISMATCH")
                space, dimensions = actual, actual_dimensions
                for row in rows:
                    value = row["embedding"]
                    if not isinstance(value, list) or len(value) != dimensions or any(type(v) not in (float, int) or not math.isfinite(v) for v in value):
                        raise RuntimeError("INVALID_EMBEDDING_VECTOR")
                    vectors.append(EmbeddingVector(value, space))
        return vectors

    def rerank(self, query, documents):
        with httpx.Client(trust_env=False, timeout=60) as client:
            credential = self.credential(client, capability="rerank")
            response = client.post(credential["baseURL"] + "/rerank",
                headers={"Authorization": "Bearer " + credential["key"]},
                json={"model": credential["model"],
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
