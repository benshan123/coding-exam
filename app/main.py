from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.responses import RedirectResponse

from app.config import (
    BGE_M3_BASE_URL,
    doc2query_available,
    embedding_configured,
    llm_configured,
)
from app.routes_v1 import router as v1_router
from app.routes_v2 import router as v2_router
from app.routes_v3 import router as v3_router
from app.store import store


@asynccontextmanager
async def lifespan(app: FastAPI):
    n = store.bootstrap_from_data_dir()
    print(f"[bootstrap] indexed {n} documents from data/")
    status = store.embedding_status()
    if status["ready"]:
        print(
            f"[bootstrap] embedding ready: mode={status['mode']}, "
            f"docs={status['docs']}, vectors={status['vectors']} via {BGE_M3_BASE_URL}"
        )
        if status["mode"] == "whole-doc" and not doc2query_available():
            print(
                "[bootstrap] hint: data/expansions/ is empty; "
                "run `python scripts/build_doc_expansion.py` to enable Doc2Query "
                "indexing (improves recall on colloquial queries)."
            )
    elif not embedding_configured():
        print(
            "[bootstrap] WARNING: BGE_M3_BASE_URL is still the placeholder. "
            "Set env var BGE_M3_BASE_URL or edit app/config.py; "
            "/v2 will return 503 until then."
        )
    else:
        print(f"[bootstrap] WARNING: embedding bootstrap failed: {status['last_error']}")
    if not llm_configured():
        print(
            "[bootstrap] WARNING: MOONSHOT_API_KEY not set; /v3 will return 503. "
            "Set env var to enable the Agent."
        )
    yield


app = FastAPI(title="On-Call Assistant", lifespan=lifespan)
app.include_router(v1_router)
app.include_router(v2_router)
app.include_router(v3_router)


@app.get("/")
def root() -> RedirectResponse:
    return RedirectResponse(url="/v1")
