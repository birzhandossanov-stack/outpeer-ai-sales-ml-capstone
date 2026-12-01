"""HTTP API for the AI Sales Request Classifier (contract: docs/FINAL_PRODUCT_ARCHITECTURE.md §7).

Run: python -m api            (binds to 127.0.0.1:8000 by default)
"""
from __future__ import annotations

import hmac
import logging
import uuid
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Header, Query, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from classifier_core.config import api_key, load_config
from classifier_core.history import AlreadyReviewed, NotFound
from classifier_core.model_registry import ModelNotReady
from classifier_core.schemas import (
    ClassifyRequest, ClassifyResponse, ErrorResponse, HistoryRecord, ModelInfoOut, ReviewRequest, Status,
)
from classifier_core.service import ClassifierService

log = logging.getLogger("classifier.api")


class ApiError(Exception):
    def __init__(self, status: int, code: str, message: str, details=None):
        self.status, self.code, self.message, self.details = status, code, message, details


def _error(status: int, code: str, message: str, details=None) -> JSONResponse:
    body = {"error": {"code": code, "message": message, "request_id": str(uuid.uuid4())}}
    if details is not None:
        body["error"]["details"] = details
    return JSONResponse(status_code=status, content=body)


def create_app(service: ClassifierService | None = None, key: str | None = None, use_env_key: bool = True) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if app.state.service is None:
            app.state.service = ClassifierService(load_config())
        yield

    app = FastAPI(title="AI Sales Request Classifier", version="1.0", lifespan=lifespan,
                  description="Рекомендации по категории и приоритету обращения. Модель обучена на синтетических "
                              "данных; каждый результат проверяет менеджер.")
    app.state.service = service
    app.state.api_key = key if key is not None else (api_key() if use_env_key else None)

    def get_service(request: Request) -> ClassifierService:
        return request.app.state.service

    def auth(request: Request, x_api_key: str | None = Header(default=None)):
        expected = request.app.state.api_key
        if expected and not (x_api_key and hmac.compare_digest(x_api_key.encode(), expected.encode())):
            raise ApiError(401, "unauthorized", "Missing or invalid X-API-Key")

    def ready_service(svc: ClassifierService = Depends(get_service)) -> ClassifierService:
        if not svc.ready:
            raise ApiError(503, "model_not_ready", "Model is not loaded or failed verification")
        return svc

    @app.middleware("http")
    async def limit_body(request: Request, call_next):
        limit = request.app.state.service.config.limits.max_body_bytes if request.app.state.service else 16384
        length = request.headers.get("content-length")
        if length and length.isdigit() and int(length) > limit:
            return _error(413, "payload_too_large", f"Body larger than {limit} bytes")
        try:
            return await call_next(request)
        except Exception:  # noqa: BLE001 - never leak internals
            log.exception("unhandled error")
            return _error(500, "internal_error", "Internal error")

    @app.exception_handler(ApiError)
    async def _api_error(_, exc: ApiError):
        return _error(exc.status, exc.code, exc.message, exc.details)

    @app.exception_handler(RequestValidationError)
    async def _validation(_, exc: RequestValidationError):
        details = [{"loc": list(e.get("loc", [])), "msg": e.get("msg", "")} for e in exc.errors()]
        if any(e.get("type") == "json_invalid" for e in exc.errors()):
            return _error(400, "bad_request", "Malformed JSON", details)
        return _error(422, "validation_error", "Request validation failed", details)

    @app.exception_handler(StarletteHTTPException)
    async def _http(_, exc: StarletteHTTPException):
        code = {404: "not_found", 405: "method_not_allowed"}.get(exc.status_code, "http_error")
        return _error(exc.status_code, code, str(exc.detail))

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/ready")
    def ready(svc: ClassifierService = Depends(get_service)):
        if not svc.ready:
            return _error(503, "model_not_ready", "Model is not loaded or failed verification")
        return {"status": "ready", "model_id": svc.model_info.model_id}

    @app.get("/v1/model", response_model=ModelInfoOut, dependencies=[Depends(auth)])
    def model(svc: ClassifierService = Depends(get_service)):
        return svc.info()

    @app.post("/v1/classify", response_model=ClassifyResponse,
              responses={401: {"model": ErrorResponse}, 413: {"model": ErrorResponse},
                         422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}},
              dependencies=[Depends(auth)])
    def classify(body: ClassifyRequest, svc: ClassifierService = Depends(ready_service)):
        try:
            return svc.classify(body)
        except ValueError as exc:
            raise ApiError(422, "validation_error", str(exc)) from exc
        except ModelNotReady as exc:
            raise ApiError(503, "model_not_ready", "Model is not loaded") from exc

    @app.get("/v1/requests", response_model=list[HistoryRecord], dependencies=[Depends(auth)])
    def list_requests(status: Status | None = None, limit: int = Query(50, ge=1, le=200),
                      offset: int = Query(0, ge=0), svc: ClassifierService = Depends(get_service)):
        return svc.list(status, limit, offset)

    @app.get("/v1/requests/{request_id}", response_model=HistoryRecord,
             responses={404: {"model": ErrorResponse}}, dependencies=[Depends(auth)])
    def get_request(request_id: str, svc: ClassifierService = Depends(get_service)):
        try:
            return svc.get(request_id)
        except NotFound as exc:
            raise ApiError(404, "not_found", "Request not found") from exc

    @app.post("/v1/requests/{request_id}/review", response_model=HistoryRecord,
              responses={404: {"model": ErrorResponse}, 409: {"model": ErrorResponse}}, dependencies=[Depends(auth)])
    def review(request_id: str, body: ReviewRequest, svc: ClassifierService = Depends(get_service)):
        try:
            return svc.review(request_id, body)
        except NotFound as exc:
            raise ApiError(404, "not_found", "Request not found") from exc
        except AlreadyReviewed as exc:
            raise ApiError(409, "already_reviewed", "Request already reviewed") from exc
        except ValueError as exc:
            raise ApiError(422, "validation_error", str(exc)) from exc

    return app


app = create_app()
