"""The one place a request's scope becomes a store predicate.

Files and their chunks are owner-scoped and carry raw content, so scope is
enforced structurally rather than remembered by each caller. Every route that
reads or removes stored content builds its predicate from :class:`ScopeFilter`.
Drift between hand-written scope clauses is the realistic failure mode; one
builder makes it impossible rather than merely reviewable.

The predicate is always ``(owner, file)`` and always goes into the store query
*before* ranking. Nothing downstream re-derives authorization from what the
store returned.
"""

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from fastapi import HTTPException, Request

PUBLIC_OWNER = "public"

OWNER_METADATA_KEY = "user_id"


@dataclass(frozen=True)
class ScopeFilter:
    """The owners a request may read, as a store-query clause."""

    owners: Tuple[str, ...]

    def owner_clause(self) -> Dict[str, Any]:
        return {OWNER_METADATA_KEY: {"$in": list(self.owners)}}

    def predicate(self, *clauses: Dict[str, Any]) -> Dict[str, Any]:
        """Combine caller clauses (e.g. file id) with the owner clause."""
        return {"$and": [*clauses, self.owner_clause()]}

    def owns(self, owner: Optional[str]) -> bool:
        """Whether a stored row's recorded owner falls inside this scope.

        A row with no recorded owner is *not* in scope. Before this release an
        absent ``user_id`` read as "belongs to everyone", which made any such
        chunk readable by every caller.
        """
        return owner in self.owners


def file_clause(file_id: str) -> Dict[str, Any]:
    return {"file_id": {"$eq": file_id}}


def files_clause(file_ids: Sequence[str]) -> Dict[str, Any]:
    return {"file_id": {"$in": list(file_ids)}}


def resolve_scope(request: Request, entity_id: Optional[str] = None) -> ScopeFilter:
    """Resolve the owners this request may read.

    Allowed owners always come strictly from verified token claims (the caller's
    ``id`` plus any verified ``entities`` claim). A caller-supplied ``entity_id``
    may only intersect/narrow the allowed set — never expand it.
    """
    user = getattr(request.state, "user", None)

    if user is None:
        # No signing key configured anywhere: only the public namespace is allowed.
        if entity_id and entity_id != PUBLIC_OWNER:
            raise HTTPException(status_code=403, detail="ENTITY_NOT_AUTHORIZED")
        return ScopeFilter(owners=(PUBLIC_OWNER,))

    raw_id = user.get("id")
    primary_owner = raw_id if isinstance(raw_id, str) and raw_id else PUBLIC_OWNER
    allowed = {primary_owner}

    raw_entities = user.get("entities")
    if isinstance(raw_entities, (list, tuple)):
        allowed.update(
            entity for entity in raw_entities if isinstance(entity, str) and entity
        )

    if entity_id:
        if entity_id not in allowed:
            raise HTTPException(status_code=403, detail="ENTITY_NOT_AUTHORIZED")
        return ScopeFilter(owners=(entity_id,))

    return ScopeFilter(owners=tuple(sorted(allowed)))


def scope_owners(scope: ScopeFilter) -> List[str]:
    return list(scope.owners)
