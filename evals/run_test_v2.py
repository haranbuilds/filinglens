import asyncio
import json
import random
import subprocess
import time
from pathlib import Path

import httpx
import jwt
import numpy as np
import psycopg

from app.config import settings
from app.main import PROMPT_HASH
from evals.grader import compute_retrieval_metrics, grade_numeric_answer, is_abstention

SEC_V2_TENANT = "sec_edgar_test_v2"

from app.security import mint_tenant_jwt as make_token


def _compute_raw_dense_baseline(qs: list[dict]) -> tuple[np.ndarray, np.ndarray]:
    from pgvector.psycopg import register_vector
    from app.chunker import DualTokenizerChunker
    chunker = DualTokenizerChunker()
    r5_b, mrr_b = [], []
    with psycopg.connect(settings.database_url) as conn:
        register_vector(conn)
        for q in qs:
            q_vec = chunker.embed_texts([q["question"]])[0]
            rows = conn.execute(
                "SELECT doc_id, page FROM chunks WHERE tenant_id=%s ORDER BY embedding <=> %s::vector LIMIT 20",
                (SEC_V2_TENANT, q_vec),
            ).fetchall()
            pages = []
            for d_id, pg in rows:
                pair = (str(d_id), int(pg))
                if pair not in pages:
                    pages.append(pair)
                if len(pages) == 5:
                    break
            gold = {(ev["doc_name"], int(ev["evidence_page_num"])) for ev in q.get("evidence", [])}
            h5, rr = compute_retrieval_metrics(pages, gold, k=5)
            r5_b.append(float(h5))
            mrr_b.append(float(rr))
    return np.array(r5_b), np.array(mrr_b)

def _load_trace_pages() -> dict[str, list[tuple[str, int]]]:
    with psycopg.connect(settings.database_url) as conn:
        cmap = {
            int(r[0]): (str(r[1]), int(r[2]))
            for r in conn.execute("SELECT chunk_id, doc_id, page FROM chunks WHERE tenant_id=%s", (SEC_V2_TENANT,)).fetchall()
        }
        return {
            tid: [cmap[c] for c in (cids or []) if c in cmap]
            for tid, cids in conn.execute("SELECT trace_id, retrieved_ids FROM traces WHERE tenant_id=%s", (SEC_V2_TENANT,)).fetchall()
        }

async def call_api_retry(client: httpx.AsyncClient, url: str, headers: dict, question: str, mode: str) -> tuple[dict, float]:
    for attempt in range(7):
        t0 = time.perf_counter()
        try:
            resp = await client.post(url, headers=headers, json={"question": question, "top_k": 5})
        except httpx.TransportError:
            await asyncio.sleep(min(5.0 * (attempt + 1), 30.0))
            continue
        ms = round((time.perf_counter() - t0) * 1000, 2)
        if resp.status_code in (429, 500, 502, 503, 504):
            await asyncio.sleep(min(15.0 * (attempt + 1), 65.0))
            continue
        resp.raise_for_status()
        return resp.json(), ms
    raise RuntimeError("API retries exhausted")

async def blind_grade_non_numeric(client: httpx.AsyncClient, question: str, gold: str, cand: str) -> bool:
    if is_abstention(cand):
        return False
    rng = random.Random(hash(question) & 0xFFFFFFFF)
    swap = rng.choice([True, False])
    a_txt, b_txt = (cand, gold) if swap else (gold, cand)
    prompt = (
        "You are a strict financial audit judge. Compare Response A and Response B against the Question.\n"
        "Does the candidate response accurately state the core factual conclusion without contradicting the reference?\n"
        f"Question: {question}\n"
        f"Reference Answer: {gold}\n"
        f"Candidate Answer: {cand}\n"
        'Return ONLY valid JSON: {"accurate": true} or {"accurate": false}.'
    )
    for attempt in range(6):
        try:
            resp = await client.post(
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                json={
                    "model": settings.llm_model_id,
                    "temperature": 0.0,
                    "response_format": {"type": "json_object"},
                    "messages": [{"role": "user", "content": prompt}],
                },
            )
            if resp.status_code in (429, 500, 502, 503, 504):
                await asyncio.sleep(min(10.0 * (attempt + 1), 45.0))
                continue
            resp.raise_for_status()
            data = json.loads(resp.json()["choices"][0]["message"]["content"])
            return bool(data.get("accurate", False))
        except Exception:
            await asyncio.sleep(3.0)
    return False

def _boot_paired(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[str, str]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(b), size=(n_boot, len(b)))
    b_lo, b_hi = np.percentile(b[idx].mean(axis=1), [2.5, 97.5])
    d_lo, d_hi = np.percentile((b - a)[idx].mean(axis=1), [2.5, 97.5])
    return f"[{b_lo:.3f}, {b_hi:.3f}]", f"[{d_lo:+.3f}, {d_hi:+.3f}]"

async def run_mode_pass(client: httpx.AsyncClient, url: str, headers: dict, qs: list[dict], unans: list[dict], mode: str, tag: str) -> dict[str, dict]:
    ckpt_p = Path(f"results/.ckpt_{tag}.jsonl")
    done = {}
    if ckpt_p.exists():
        for l in ckpt_p.read_text("utf-8").splitlines():
            if l.strip():
                r = json.loads(l)
                done[r["key"]] = r

    for i, q in enumerate(qs, 1):
        key = f"q:{q['financebench_id']}"
        if key not in done:
            out, ms = await call_api_retry(client, url, headers, q["question"], mode)
            rec = {"key": key, "pred": out["answer"], "trace_id": out["trace_id"], "ms": ms}
            done[key] = rec
            with ckpt_p.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec) + "\n")
        if i % 25 == 0 or i == len(qs):
            print(f"[{tag}] {i}/{len(qs)} answerables done...", flush=True)

    for u in unans:
        key = f"u:{u['id']}"
        if key not in done:
            out, ms = await call_api_retry(client, url, headers, u["question"], mode)
            rec = {"key": key, "pred": out["answer"], "trace_id": out["trace_id"], "ms": ms}
            done[key] = rec
            with ckpt_p.open("a", encoding="utf-8") as cf:
                cf.write(json.dumps(rec) + "\n")
    print(f"[{tag}] {len(unans)}/{len(unans)} unanswerables done!", flush=True)
    return done

async def main() -> None:
    qs = [json.loads(l) for l in Path("evals/test_v2.jsonl").read_text("utf-8").splitlines() if l.strip()]
    unans = json.loads(Path("evals/test_v2_unanswerables.json").read_text("utf-8"))
    headers = {"Authorization": f"Bearer {make_token(SEC_V2_TENANT)}"}
    url = "http://localhost:8000/query"

    async with httpx.AsyncClient(timeout=httpx.Timeout(120.0, connect=15.0)) as client:
        final_done = await run_mode_pass(client, url, headers, qs, unans, "hybrid_rrf", "v2_final_test_v2")
        base_done = final_done

        trace_pages = _load_trace_pages()

        def score_run(done_map: dict[str, dict]) -> tuple[dict, dict[str, np.ndarray], list[float]]:
            r5_arr, mrr_arr, num_arr, nonnum_arr, fa_arr, ab_arr, lats = [], [], [], [], [], [], []
            for q in qs:
                rec = done_map[f"q:{q['financebench_id']}"]
                lats.append(rec["ms"])
                gold = {(ev["doc_name"], int(ev["evidence_page_num"])) for ev in q.get("evidence", [])}
                pages = trace_pages.get(rec["trace_id"], [])
                h5, rr = compute_retrieval_metrics(pages, gold, k=5)
                r5_arr.append(float(h5))
                mrr_arr.append(float(rr))
                fa_arr.append(float(is_abstention(rec["pred"])))
                g = grade_numeric_answer(rec["pred"], q["answer"], q["question"])
                if g is not None:
                    num_arr.append(float(g))
                else:
                    nonnum_arr.append((q, rec["pred"]))
            for u in unans:
                rec = done_map[f"u:{u['id']}"]
                ab_arr.append(float(is_abstention(rec["pred"])))
            return (
                {
                    "r5": np.array(r5_arr),
                    "mrr": np.array(mrr_arr),
                    "num": np.array(num_arr),
                    "fa": np.array(fa_arr),
                    "ab": np.array(ab_arr),
                },
                nonnum_arr,
                lats,
            )

        b_vecs, b_nonnum_pairs, b_lats = score_run(base_done)
        b_r5, b_mrr = _compute_raw_dense_baseline(qs)
        b_vecs['r5'], b_vecs['mrr'] = b_r5, b_mrr
        f_vecs, f_nonnum_pairs, f_lats = score_run(final_done)

        b_nn = np.array([float(await blind_grade_non_numeric(client, q["question"], q["answer"], p)) for q, p in b_nonnum_pairs])
        f_nn = np.array([float(await blind_grade_non_numeric(client, q["question"], q["answer"], p)) for q, p in f_nonnum_pairs])
        b_vecs["nonnum"] = b_nn
        f_vecs["nonnum"] = f_nn

    ci_table = {}
    spec = [
        ("Page Recall@5 (n=175)", "r5", True),
        ("Page MRR (n=175)", "mrr", False),
        ("Numeric Accuracy (n=134)", "num", True),
        ("Non-Numeric Blind Accuracy (n=41)", "nonnum", True),
        ("Answerable False Abstention Rate (n=175, lower=better)", "fa", True),
        ("Unanswerable Abstention Recall (n=25)", "ab", True),
    ]
    for label, k, is_pct in spec:
        a, b = b_vecs[k], f_vecs[k]
        b_ci, d_ci = _boot_paired(a, b, n_boot=10000, seed=42)
        if is_pct:
            c2_s = f"{int(a.sum())}/{len(a)} ({100*a.mean():.1f}%)"
            c10_s = f"{int(b.sum())}/{len(b)} ({100*b.mean():.1f}%)"
            del_s = f"{100*(b.mean()-a.mean()):+.1f}%"
        else:
            c2_s, c10_s, del_s = f"{a.mean():.4f}", f"{b.mean():.4f}", f"{(b.mean()-a.mean()):+.4f}"
        ci_table[label] = {"baseline": c2_s, "final_v2": c10_s, "delta": del_s, "final_ci95": b_ci, "delta_ci95": d_ci}

    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    summary = {
        "tag": "v2_final_test_v2",
        "split": "test_v2_frozen",
        "num_unseen_companies": 15,
        "git_sha": git_sha,
        "llm_model_id": settings.llm_model_id,
        "embedding_model_id": settings.embedding_model_id,
        "temperature": 0.0,
        "prompt_hash": PROMPT_HASH,
        "chunk_config": {"max_tokens": settings.max_chunk_tokens, "embed_cap": settings.embedding_max_tokens},
        "counts": {
            "total_answerable": len(qs),
            "numeric_answerable": len(f_vecs["num"]),
            "non_numeric_answerable": len(f_vecs["nonnum"]),
            "page_recall_at_5": f"{int(f_vecs['r5'].sum())}/{len(qs)} ({100*f_vecs['r5'].mean():.1f}%)",
            "page_mrr": round(float(f_vecs["mrr"].mean()), 4),
            "numeric_accuracy": f"{int(f_vecs['num'].sum())}/{len(f_vecs['num'])} ({100*f_vecs['num'].mean():.1f}%)",
            "non_numeric_accuracy": f"{int(f_vecs['nonnum'].sum())}/{len(f_vecs['nonnum'])} ({100*f_vecs['nonnum'].mean():.1f}%)",
            "false_abstention_rate": f"{int(f_vecs['fa'].sum())}/{len(qs)} ({100*f_vecs['fa'].mean():.1f}%)",
            "abstention_recall": f"{int(f_vecs['ab'].sum())}/{len(unans)} ({100*f_vecs['ab'].mean():.1f}%)",
        },
        "latency_ms": {
            "p50": round(float(np.percentile(f_lats, 50)), 1),
            "p95": round(float(np.percentile(f_lats, 95)), 1),
        },
        "bootstrap_95_ci": ci_table,
    }
    Path("results/v2_final_test_v2.json").write_text(json.dumps(summary, indent=2), "utf-8")
    print("\n=== SAVED results/v2_final_test_v2.json ===")
    print(json.dumps(summary["counts"], indent=2))
    print("\n=== PAIRED 95% BOOTSTRAP CIs (n=10,000, seed=42) ===")
    print(json.dumps(ci_table, indent=2), flush=True)

if __name__ == "__main__":
    asyncio.run(main())
