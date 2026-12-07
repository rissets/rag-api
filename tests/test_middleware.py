import os
import jwt
import pytest
from app.middleware import security_middleware

# Dummy Request class for testing.
class DummyRequest:
    def __init__(self, path, headers):
        self.url = type("URL", (), {"path": path})
        self.headers = headers
        self.state = type("State", (), {})()

async def dummy_call_next(request):
    return type("DummyResponse", (), {"status_code": 200})()

@pytest.fixture
def valid_jwt_header():
    jwt_secret = "testsecret"
    os.environ["JWT_SECRET"] = jwt_secret
    payload = {"id": "testuser", "exp": 9999999999}
    token = jwt.encode(payload, jwt_secret, algorithm="HS256")
    return {"Authorization": f"Bearer {token}"}

@pytest.fixture
def invalid_jwt_header():
    return {"Authorization": "Bearer invalidtoken"}

@pytest.mark.asyncio
async def test_security_middleware_valid(valid_jwt_header):
    request = DummyRequest("/protected", valid_jwt_header)
    response = await security_middleware(request, dummy_call_next)
    assert response.status_code == 200
    assert hasattr(request.state, "user")
    assert request.state.user["id"] == "testuser"

@pytest.mark.asyncio
async def test_security_middleware_invalid(invalid_jwt_header):
    request = DummyRequest("/protected", invalid_jwt_header)
    response = await security_middleware(request, dummy_call_next)
    assert response.status_code == 401


@pytest.mark.asyncio
async def test_security_middleware_propagates_delegation_context_in_governed_mode(monkeypatch):
    import time
    from app.services.governed_embeddings import delegation_context, principal_context

    monkeypatch.setenv("JWT_SECRET", "testsecret")
    monkeypatch.setenv("BPBATAM_GOVERNED_EMBEDDINGS", "true")
    now = int(time.time())
    token = jwt.encode(
        {
            "id": "0" * 24,
            "scope": "rag_workload",
            "aud": "librechat-rag",
            "delegation": "signed-delegation-token",
            "iat": now,
            "exp": now + 60,
        },
        "testsecret",
        algorithm="HS256",
    )
    seen = {}

    async def capture_context(request):
        seen["principal"] = principal_context.get()
        seen["delegation"] = delegation_context.get()
        return type("DummyResponse", (), {"status_code": 200})()

    request = DummyRequest("/query", {"Authorization": f"Bearer {token}"})
    response = await security_middleware(request, capture_context)
    assert response.status_code == 200
    assert seen == {"principal": "0" * 24, "delegation": "signed-delegation-token"}
    assert principal_context.get() is None
    assert delegation_context.get() is None


@pytest.mark.asyncio
async def test_security_middleware_prefers_dedicated_rag_jwt_secret(monkeypatch):
    import time

    monkeypatch.delenv("JWT_SECRET", raising=False)
    monkeypatch.setenv("RAG_JWT_SECRET", "dedicated-rag-secret")
    monkeypatch.setenv("BPBATAM_GOVERNED_EMBEDDINGS", "true")
    now = int(time.time())
    claims = {
        "id": "0" * 24,
        "scope": "rag_workload",
        "aud": "librechat-rag",
        "iat": now,
        "exp": now + 60,
    }
    good = jwt.encode(claims, "dedicated-rag-secret", algorithm="HS256")
    wrong = jwt.encode(claims, "bpchat-session-secret", algorithm="HS256")

    ok = await security_middleware(
        DummyRequest("/query", {"Authorization": f"Bearer {good}"}), dummy_call_next
    )
    assert ok.status_code == 200

    rejected = await security_middleware(
        DummyRequest("/query", {"Authorization": f"Bearer {wrong}"}), dummy_call_next
    )
    assert rejected.status_code == 401

    # Even if JWT_SECRET is also set, RAG_JWT_SECRET takes strict precedence
    monkeypatch.setenv("JWT_SECRET", "bpchat-session-secret")
    still_rejected = await security_middleware(
        DummyRequest("/query", {"Authorization": f"Bearer {wrong}"}), dummy_call_next
    )
    assert still_rejected.status_code == 401