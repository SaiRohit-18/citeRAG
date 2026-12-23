"""FastAPI service. Run: uvicorn citerag.api:app --reload"""

import logging
import tempfile
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated

from fastapi import FastAPI, File, HTTPException, Request, UploadFile
from fastapi.concurrency import run_in_threadpool

from citerag import __version__
from citerag.config import get_settings
from citerag.ingest.loaders import SUPPORTED
from citerag.models import IngestResponse, QueryRequest, QueryResponse
from citerag.pipeline import RAGPipeline

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
log = logging.getLogger("citerag")

MAX_UPLOAD_BYTES = 25 * 1024 * 1024


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Tests inject a pipeline beforehand; otherwise build the real one (loads models once).
    if getattr(app.state, "pipeline", None) is None:
        log.info("Loading models and index...")
        app.state.pipeline = RAGPipeline.from_settings(get_settings())
        log.info("Ready: %d chunks indexed", app.state.pipeline.retriever.store.count())
    yield


app = FastAPI(
    title="CiteRAG",
    description="Hybrid-search RAG with cited answers and built-in evaluation.",
    version=__version__,
    lifespan=lifespan,
)


def _pipeline(request: Request) -> RAGPipeline:
    return request.app.state.pipeline


@app.get("/health")
def health(request: Request) -> dict:
    return {"status": "ok", "chunks": _pipeline(request).retriever.store.count()}


@app.post("/query", response_model=QueryResponse)
def query(body: QueryRequest, request: Request) -> QueryResponse:
    try:
        response = _pipeline(request).query(body.question, top_k=body.top_k, mode=body.mode)
    except Exception as exc:  # surface LLM/provider errors as 502, not a stack trace
        log.exception("Query failed")
        raise HTTPException(status_code=502, detail=f"Generation failed: {type(exc).__name__}") from exc
    log.info("query mode=%s latency=%s", body.mode, response.latency_ms)
    return response


@app.post("/ingest", response_model=IngestResponse)
async def ingest(request: Request, files: Annotated[list[UploadFile], File()]) -> IngestResponse:
    with tempfile.TemporaryDirectory() as tmp:
        for f in files:
            name = Path(f.filename or "").name  # strip any path components
            if Path(name).suffix.lower() not in SUPPORTED:
                raise HTTPException(400, f"Unsupported file type: {name}. Allowed: {sorted(SUPPORTED)}")
            data = await f.read()
            if len(data) > MAX_UPLOAD_BYTES:
                raise HTTPException(413, f"{name} is larger than 25 MB")
            (Path(tmp) / name).write_bytes(data)
        # embedding is CPU-bound: run it off the event loop
        n_files, n_chunks = await run_in_threadpool(_pipeline(request).ingest, tmp)
    return IngestResponse(files=n_files, chunks=n_chunks)
