# app/middleware.py
import os
import jwt
from jwt import PyJWTError
from fastapi import Request
from datetime import datetime, timezone
from fastapi.responses import JSONResponse
from app.config import logger


async def security_middleware(request: Request, call_next):
    async def next_middleware_call():
        return await call_next(request)

    if request.url.path in {"/docs", "/openapi.json", "/health"}:
        return await next_middleware_call()

    governed = os.getenv("BPBATAM_GOVERNED_EMBEDDINGS") == "true"
    jwt_secret = (os.getenv("RAG_JWT_SECRET") or "").strip() or (os.getenv("JWT_SECRET") or "").strip()
    if not jwt_secret:
        if governed:
            return JSONResponse(status_code=503, content={"detail":"RAG_AUTH_NOT_CONFIGURED"})
        logger.warn("RAG_JWT_SECRET/JWT_SECRET not found in environment variables")
        return await next_middleware_call()

    authorization = request.headers.get("Authorization")
    if not authorization or not authorization.startswith("Bearer "):
        logger.info(
            f"Unauthorized request with missing or invalid Authorization header to: {request.url.path}"
        )
        return JSONResponse(
            status_code=401,
            content={"detail": "Missing or invalid Authorization header"},
        )

    token = authorization.split(" ")[1]
    try:
        payload = jwt.decode(
            token, jwt_secret, algorithms=["HS256"],
            audience="librechat-rag" if governed else None,
            options={"require": ["exp", "iat", "aud"]} if governed else {"verify_aud":False},
        )
        if governed and (payload.get("scope") != "rag_workload" or payload["exp"] - payload["iat"] > 60):
            return JSONResponse(status_code=403, content={"detail": "RAG_WORKLOAD_REQUIRED"})
        exp_timestamp = payload.get("exp")
        if exp_timestamp and datetime.now(tz=timezone.utc) > datetime.fromtimestamp(
            exp_timestamp, tz=timezone.utc
        ):
            logger.info(
                f"Unauthorized request with expired token to: {request.url.path}"
            )
            return JSONResponse(
                status_code=401, content={"detail": "Token has expired"}
            )

        request.state.user = payload

    except (PyJWTError, TypeError, ValueError):
        return JSONResponse(status_code=401, content={"detail": "Invalid workload token"})

    if os.getenv("BPBATAM_GOVERNED_EMBEDDINGS")=="true":
        from app.services.governed_embeddings import delegation_context, principal_context
        principal=payload.get("id")
        if not isinstance(principal,str) or not principal:
            return JSONResponse(status_code=403,content={"detail":"EMBEDDING_PRINCIPAL_REQUIRED"})
        delegation=payload.get("delegation")
        context=principal_context.set(principal)
        delegation_ctx=delegation_context.set(
            delegation if isinstance(delegation, str) and delegation else None
        )
        try:return await next_middleware_call()
        finally:
            delegation_context.reset(delegation_ctx)
            principal_context.reset(context)
    return await next_middleware_call()