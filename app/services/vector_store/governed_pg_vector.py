"""Keep vector spaces separate; build a missing space only within the caller's ACL."""
import hashlib
import json
import logging
import os
import uuid

from sqlalchemy import text
from sqlalchemy.orm import Session
from langchain_core.documents import Document

from .async_pg_vector import AsyncPgVector
from .extended_pg_vector import ExtendedPgVector

logger = logging.getLogger(__name__)
SPACE = "bp_embedding_space"
SOURCE = "bp_embedding_source"


class GovernedPgVector(AsyncPgVector):
    def add_texts(self, texts, metadatas=None, ids=None, **kwargs):
        texts = list(texts)
        if not texts:
            return []
        vectors = self.embedding_function.embed_documents(texts)
        metadata = []
        for original, vector in zip(metadatas or [{} for _ in texts], vectors):
            metadata.append({**original, SPACE: vector.space,
                             SOURCE: original.get(SOURCE) or str(uuid.uuid4())})
        return self.add_embeddings(texts, vectors, metadatas=metadata, ids=ids, **kwargs)

    def _ensure_space(self, space, filter, dimensions):
        if not filter:
            raise ValueError("A scoped retrieval predicate is required")
        # Cross-process transaction lock prevents duplicate copies on simultaneous first searches.
        lock = json.dumps([self.collection_name, space, filter], sort_keys=True)
        lock_id = int.from_bytes(hashlib.sha256(lock.encode()).digest()[:8], "big", signed=True)
        with Session(self._bind) as session:
            session.execute(text("SELECT pg_advisory_xact_lock(:key)"), {"key": lock_id})
            clause = self._collection_clause(session)
            if clause is None:
                return
            rows = session.query(self.EmbeddingStore).filter(
                clause, self._create_filter_clause(filter)).all()
            sources, present = {}, set()
            for row in rows:
                metadata = dict(row.cmetadata or {})
                source = metadata.get(SOURCE, str(row.uuid))
                old_space = metadata.get(SPACE) or os.environ["BPBATAM_LEGACY_EMBEDDING_SPACE"]
                if SOURCE not in metadata or SPACE not in metadata:
                    row.cmetadata = {**metadata, SOURCE: source, SPACE: old_space}
                    session.add(row)
                sources.setdefault(source, row)
                if old_space == space:
                    present.add(source)
            missing = [(source, row) for source, row in sources.items() if source not in present]
            for offset in range(0, len(missing), 32):
                batch = missing[offset:offset + 32]
                vectors = self.embedding_function.embed_documents(
                    [row.document for _, row in batch], space=space, dimensions=dimensions)
                for (source, row), vector in zip(batch, vectors):
                    if vector.space != space:
                        raise ValueError("Embedding space changed during indexing")
                    session.add(self.EmbeddingStore(
                        document=row.document, embedding=list(vector), custom_id=row.custom_id,
                        collection_id=row.collection_id,
                        cmetadata={**row.cmetadata, SOURCE: source, SPACE: space}))
            session.commit()

    def similarity_search_with_score_by_vector(self, embedding, k=4, filter=None):
        space = getattr(embedding, "space", None)
        if not space:
            raise ValueError("Embedding space is required")
        try:
            self._ensure_space(space, filter, len(embedding))
        except RuntimeError as error:
            if str(error) != "EMBEDDING_SPACE_MISMATCH" or not getattr(embedding, "query", None):
                raise
            replacement = self.embedding_function.embed_query(embedding.query)
            if replacement.space == space:
                raise
            embedding, space = replacement, replacement.space
            self._ensure_space(space, filter, len(embedding))
        scoped = {"$and": [filter, {SPACE: {"$eq": space}}]}
        query = getattr(embedding, "query", None)
        count = min(max(k * 4, k), 128) if query else k
        results = super().similarity_search_with_score_by_vector(embedding, count, scoped)
        if query and results:
            try:
                ranks = self.embedding_function.rerank(query, [d.page_content for d, _ in results])
                indices = [r["index"] for r in ranks]
                if sorted(indices) != list(range(len(results))):
                    raise ValueError("Invalid rerank indices")
                results = [results[i] for i in indices]
            except Exception as error:
                logger.warning("Rerank unavailable; preserving vector order | error_type=%s", type(error).__name__)
        return results[:k]

    async def asimilarity_search_with_score_by_vector(self, embedding, k=4, filter=None, executor=None):
        return await self._run_in_executor(executor or self._get_thread_pool(),
            self.similarity_search_with_score_by_vector, embedding, k, filter)

    async def get_documents_by_ids(self, ids, owners, executor=None):
        return await self._run_in_executor(executor or self._get_thread_pool(), self._documents_by_ids, ids, owners)

    def _documents_by_ids(self, ids, owners):
        documents = ExtendedPgVector.get_documents_by_ids(self, ids, owners)
        unique = {}
        for document in documents:
            key = document.metadata.get(SOURCE) or (document.page_content, json.dumps(document.metadata, sort_keys=True))
            unique.setdefault(key, document)
        return list(unique.values())
