import hashlib
import json
import time
import uuid
from contextlib import asynccontextmanager
import httpx
from fastapi import FastAPI
from pgvector.psycopg import register_vector_async
from psycopg_pool import AsyncConnectionPool
from pydantic import BaseModel, ConfigDict, Field
from app.chunker import DualTokenizerChunker
from app.config import settings

SYSTEM_PROMPT = (
    "You are a precise financial filing analyst. Answer the question strictly using the provided "
    "SEC filing excerpts. State exact numbers and units when disclosed; if the answer is not in "
    "the excerpts, state that it is not disclosed in the provided context."
)
PROMPT_HASH = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()

class QueryRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str = Field(min_length=3, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)

class Citation(BaseModel):
    doc_id: str
    page: int
    chunk_id: int

class QueryResponse(BaseModel):
    answer: str
    citations: list[Citation]
    trace_id: str

class AppState:
    pool: AsyncConnectionPool
    chunker: DualTokenizerChunker
    http: httpx.AsyncClient

state = AppState()

@asynccontextmanager
async def lifespan(_: FastAPI):
    state.chunker = DualTokenizerChunker()
    state.http = httpx.AsyncClient(timeout=45.0)
    state.pool = AsyncConnectionPool(
        conninfo=settings.database_url,
        min_size=1,
        max_size=10,
        configure=register_vector_async,
        open=False,
    )
    await state.pool.open()
    yield
    await state.http.aclose()
    await state.pool.close()

app = FastAPI(title="FilingLens", version="0.1.0", lifespan=lifespan)

@app.get("/health")
async def health() -> dict[str, str]:
    return {"status": "ok"}

@app.post("/query", response_model=QueryResponse)
async def query_filings(req: QueryRequest) -> QueryResponse:
    t_start = time.perf_counter()

    t0 = time.perf_counter()
    q_vec = state.chunker.embed_texts([req.question])[0]
    embed_ms = round((time.perf_counter() - t0) * 1000, 2)

    t1 = time.perf_counter()
    async with state.pool.connection() as conn:
        rows = await (
            await conn.execute(
                """
                SELECT chunk_id, doc_id, page, text, 1 - (embedding <=> %s::vector) AS score
                FROM chunks
                WHERE tenant_id = %s
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (q_vec, settings.eval_tenant_id, q_vec, req.top_k),
            )
        ).fetchall()
    retrieve_ms = round((time.perf_counter() - t1) * 1000, 2)

    context_blocks = [
        f"[chunk_id={r[0]} | doc_id={r[1]} | page={r[2]}]\n{r[3]}" for r in rows
    ]
    user_prompt = "Excerpts:\n\n" + "\n\n---\n\n".join(context_blocks) + f"\n\nQuestion: {req.question}"

    t2 = time.perf_counter()
    resp = await state.http.post(
        f"{settings.llm_base_url.rstrip('/')}/chat/completions",
        headers={"Authorization": f"Bearer {settings.llm_api_key}"},
        json={
            "model": settings.llm_model_id,
            "temperature": 0.0,
            "messages": [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": user_prompt},
            ],
        },
    )
    resp.raise_for_status()
    raw_answer = resp.json()["choices"][0]["message"]["content"] or ""
    llm_ms = round((time.perf_counter() - t2) * 1000, 2)
    total_ms = round((time.perf_counter() - t_start) * 1000, 2)

    trace_id = f"tr_{uuid.uuid4().hex[:16]}"
    latency_payload = {
        "embed_ms": embed_ms,
        "retrieve_ms": retrieve_ms,
        "llm_ms": llm_ms,
        "total_ms": total_ms,
    }

    async with state.pool.connection() as conn:
        await conn.execute(
            """
            INSERT INTO traces (
                trace_id, tenant_id, question, retrieved_ids, retrieved_scores,
                prompt, raw_output, latency_ms, model_id, prompt_hash
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s, %s)
            """,
            (
                trace_id,
                settings.eval_tenant_id,
                req.question,
                [int(r[0]) for r in rows],
                [float(r[4]) for r in rows],
                user_prompt,
                raw_answer,
                json.dumps(latency_payload),
                settings.llm_model_id,
                PROMPT_HASH,
            ),
        )

    citations = [Citation(doc_id=r[1], page=r[2], chunk_id=r[0]) for r in rows]
    return QueryResponse(answer=raw_answer, citations=citations, trace_id=trace_id)
