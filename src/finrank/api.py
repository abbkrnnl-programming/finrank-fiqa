"""HTTP service. Start it with: uvicorn finrank.api:app"""

from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, ConfigDict, Field, StrictBool, StrictInt, StringConstraints

from finrank.service import RERANK_DEPTH, Engine, load_engine

Query = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=1000)]


class SearchRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelled field is an error, not ignored

    query: Query
    top_k: StrictInt = Field(default=10, ge=1, le=RERANK_DEPTH)
    rerank: StrictBool = False


class Result(BaseModel):
    id: str
    score: float  # cosine similarity, or the blended z-score after reranking
    text: str


class Timing(BaseModel):
    wait_ms: float  # waiting for earlier requests
    encode_ms: float
    search_ms: float
    rerank_ms: float | None = None
    total_ms: float


class SearchResponse(BaseModel):
    query: str
    reranked: bool
    results: list[Result]
    timing: Timing


class Health(BaseModel):
    status: str
    documents: int
    reranker: bool


def create_app(load: Callable[[], Engine] = load_engine) -> FastAPI:
    """`load` runs once at startup. Tests pass a toy engine."""

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.engine = load()
        yield

    app = FastAPI(title="finrank-fiqa", lifespan=lifespan)

    @app.get("/health")
    def health(request: Request) -> Health:
        engine: Engine = request.app.state.engine
        return Health(
            status="ok", documents=len(engine.doc_ids), reranker=engine.reranker is not None
        )

    # A normal function, not async: FastAPI runs it in a thread, so /health stays responsive.
    @app.post("/search", response_model_exclude_none=True)
    def search(body: SearchRequest, request: Request) -> SearchResponse:
        engine: Engine = request.app.state.engine
        if body.rerank and engine.reranker is None:
            raise HTTPException(503, "no reranker is loaded")
        results, timing = engine.search(body.query, body.top_k, body.rerank)
        return SearchResponse(
            query=body.query, reranked=body.rerank, results=results, timing=timing
        )

    return app


app = create_app()
