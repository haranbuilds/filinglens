import argparse
import asyncio
import csv
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path

import httpx
import numpy as np
import pymupdf

from app.chunker import compute_pipeline_hash
from app.config import settings
from app.security import mint_tenant_jwt
from evals.grader import compute_retrieval_metrics, grade_numeric_answer, is_abstention

SYSTEM_PROMPT = (
    "You are a precise financial filing analyst. Answer the question strictly using the provided "
    "SEC filing excerpts. State exact numbers and units when disclosed; if the answer is not in "
    "the excerpts, state that it is not disclosed in the provided context."
)
PROMPT_HASH = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()

def get_git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    except Exception:
        return "unknown"

async def call_llm(client: httpx.AsyncClient, prompt: str) -> tuple[str, int, int, float]:
    t0 = time.perf_counter()
    last_err = ""
    for attempt in range(7):
        try:
            resp = await client.post(
                f"{settings.llm_base_url.rstrip('/')}/chat/completions",
                headers={"Authorization": f"Bearer {settings.llm_api_key}"},
                json={
                    "model": settings.llm_model_id,
                    "temperature": 0.0,
                    "messages": [
                        {"role": "system", "content": SYSTEM_PROMPT},
                        {"role": "user", "content": prompt},
                    ],
                },
            )
        except httpx.HTTPError as exc:
            last_err = str(exc)
            await asyncio.sleep(5.0 * (attempt + 1))
            continue
        if resp.status_code in (429, 500, 502, 503, 504):
            last_err = f"HTTP {resp.status_code}: {resp.text[:200]}"
            base_wait = 15.0 * (attempt + 1) if resp.status_code == 429 else 5.0 * (attempt + 1)
            try:
                wait_s = float(resp.headers.get("retry-after", base_wait))
            except ValueError:
                wait_s = base_wait
            await asyncio.sleep(min(max(wait_s, 5.0) + 1.0, 65.0))
            continue
        resp.raise_for_status()
        data = resp.json()
        usage = data.get("usage", {})
        choices = data.get("choices") or []
        ans = (choices[0].get("message", {}).get("content") if choices else "") or ""
        return ans, usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0), (time.perf_counter() - t0) * 1000
    raise RuntimeError(f"LLM failed after 7 attempts: {last_err}")

async def post_query(client: httpx.AsyncClient, api_url: str, question: str) -> dict:
    for attempt in range(5):
        try:
            token = mint_tenant_jwt(settings.eval_tenant_id)
            r = await client.post(f"{api_url}/query", headers={"Authorization": f"Bearer {token}"}, json={"question": question, "top_k": 5})
            if r.status_code < 500:
                r.raise_for_status()
                return r.json()
        except httpx.HTTPError:
            if attempt == 4:
                raise
        await asyncio.sleep(6.0 * (attempt + 1))
    r.raise_for_status()
    return r.json()

async def run_split(split: str, api_url: str, oracle: bool = False, tag_prefix: str = "c2_baseline") -> dict:
    split_data = json.loads(Path(f"evals/{split}_ids.json").read_text("utf-8"))
    target_ids = set(split_data["question_ids"])
    all_qs = [json.loads(line) for line in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines() if line]
    qs = [q for q in all_qs if q["financebench_id"] in target_ids]
    unans = json.loads(Path("evals/unanswerables.json").read_text("utf-8"))[split]

    results_dir = Path("results")
    results_dir.mkdir(exist_ok=True)

    run_name = "c2_oracle_dev" if oracle else f"{tag_prefix}_{split}"
    ckpt_path = results_dir / f".ckpt_{run_name}.jsonl"
    cached: dict[str, dict] = {}
    if ckpt_path.exists():
        for line in ckpt_path.read_text("utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cached[row["key"]] = row

    blind_rows, per_question = [], []
    recalls, mrrs, num_hits, latencies = [], [], [], []
    non_num_total = 0

    async with httpx.AsyncClient(timeout=httpx.Timeout(240.0, connect=15.0)) as client:
        for idx, q in enumerate(qs, start=1):
            qid = q["financebench_id"]
            gold_ans = q["answer"]
            gold_pages = {(ev["doc_name"], int(ev["evidence_page_num"])) for ev in q.get("evidence", [])}
            key = f"q:{qid}"

            if key in cached:
                rec = cached[key]
                pred, trace_id = rec["pred"], rec["trace_id"]
                hit, rr, lat_ms = bool(rec["hit"]), float(rec["rr"]), float(rec["lat_ms"])
            else:
                if oracle:
                    assert split == "dev", "Oracle test is strictly forbidden on held-out test!"
                    pages_txt = []
                    for doc_name, pg in sorted(gold_pages):
                        with pymupdf.open(Path("data/pdfs") / f"{doc_name}.pdf") as pdf:
                            pages_txt.append(f"[doc_id={doc_name} | page={pg}]\n{pdf[pg].get_text('text')}")
                    prompt = "Excerpts:\n\n" + "\n\n---\n\n".join(pages_txt) + f"\n\nQuestion: {q['question']}"
                    pred, _, _, lat_ms = await call_llm(client, prompt)
                    hit, rr, trace_id = True, 1.0, f"oracle_{qid}"
                else:
                    t0 = time.perf_counter()
                    body = await post_query(client, api_url, q["question"])
                    lat_ms = (time.perf_counter() - t0) * 1000
                    pred, trace_id = body["answer"], body["trace_id"]
                    ret_pages = [(c["doc_id"], int(c["page"])) for c in body["citations"]]
                    hit, rr = compute_retrieval_metrics(ret_pages, gold_pages, k=5)

                rec = {"key": key, "qid": qid, "trace_id": trace_id, "pred": pred, "hit": int(hit), "rr": rr, "lat_ms": round(lat_ms, 2)}
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write(json.dumps(rec) + "\n")
                await asyncio.sleep(4.2)

            recalls.append(int(hit))
            mrrs.append(rr)
            latencies.append(lat_ms)

            num_grade = grade_numeric_answer(pred, gold_ans, q["question"])
            if num_grade is None:
                non_num_total += 1
                if not oracle:
                    blind_rows.append({
                        "blind_id": hashlib.sha256(f"{run_name}_{qid}".encode()).hexdigest()[:10],
                        "question_id": qid,
                        "question": q["question"],
                        "gold_answer": gold_ans,
                        "model_answer": pred,
                        "grade": "",
                    })
            else:
                num_hits.append(int(num_grade))

            if split == "dev":
                per_question.append({"question_id": qid, "trace_id": trace_id, "recall_at_5": int(hit), "rr": round(rr, 4), "numeric_correct": num_grade, "latency_ms": round(lat_ms, 1)})
                print(f"[{idx}/{len(qs)}] {qid} | R@5={int(hit)} | Num={num_grade} | {lat_ms:.0f}ms", flush=True)
            elif idx % 20 == 0 or idx == len(qs):
                print(f"[test progress] {idx}/{len(qs)} completed...", flush=True)

        abstain_hits = 0
        if not oracle:
            for u_idx, u in enumerate(unans):
                ukey = f"u:{u.get('id', u_idx)}"
                if ukey in cached:
                    u_ans, u_trace = cached[ukey]["pred"], cached[ukey]["trace_id"]
                else:
                    ubody = await post_query(client, api_url, u["question"])
                    u_ans, u_trace = ubody["answer"], ubody["trace_id"]
                    with ckpt_path.open("a", encoding="utf-8") as cf:
                        cf.write(json.dumps({"key": ukey, "trace_id": u_trace, "pred": u_ans}) + "\n")
                    await asyncio.sleep(4.2)
                abstained = is_abstention(u_ans)
                abstain_hits += int(abstained)
                if split == "dev":
                    per_question.append({"probe_id": u.get("id", f"unans_{u_idx}"), "trace_id": u_trace, "abstained": abstained})

    if blind_rows:
        rng = random.Random(42)
        rng.shuffle(blind_rows)
        csv_name = f"non_numeric_blind_{run_name}.csv" if tag_prefix != "c2_baseline" else ("non_numeric_blind_c2.csv" if split == "dev" else f"non_numeric_blind_c2_{split}.csv")
        with (results_dir / csv_name).open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["blind_id", "question_id", "question", "gold_answer", "model_answer", "grade"])
            w.writeheader()
            w.writerows(blind_rows)

    summary = {
        "git_sha": get_git_sha(),
        "split": split,
        "oracle": oracle,
        "llm_model_id": settings.llm_model_id,
        "embedding_model_id": settings.embedding_model_id,
        "reranker_model_id": settings.reranker_model_id,
        "temperature": 0.0,
        "chunk_config": {"max_tokens": settings.max_chunk_tokens, "pipeline_hash": compute_pipeline_hash()},
        "prompt_hash": PROMPT_HASH,
        "counts": {
            "total_answerable": len(qs),
            "numeric_answerable": len(num_hits),
            "non_numeric_answerable": non_num_total,
            "page_recall_at_5": f"{sum(recalls)}/{len(recalls)} ({100 * sum(recalls) / len(recalls):.1f}%)",
            "page_mrr": round(float(np.mean(mrrs)), 4),
            "numeric_accuracy": f"{sum(num_hits)}/{len(num_hits)} ({100 * sum(num_hits) / max(1, len(num_hits)):.1f}%)",
            "abstention_recall": f"{abstain_hits}/{len(unans)} ({100 * abstain_hits / len(unans):.1f}%)" if not oracle else "N/A",
        },
        "latency_ms": {"p50": round(float(np.percentile(latencies, 50)), 1), "p95": round(float(np.percentile(latencies, 95)), 1)},
    }
    if split == "dev":
        summary["dev_items"] = per_question

    out_path = results_dir / f"{run_name}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== Saved {out_path} ===")
    print(json.dumps(summary["counts"], indent=2))
    return summary

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "dev_v2", "test"], required=True)
    ap.add_argument("--oracle", action="store_true")
    ap.add_argument("--api-url", default="http://localhost:8000")
    ap.add_argument("--tag", default="c2_baseline")
    args = ap.parse_args()
    asyncio.run(run_split(args.split, args.api_url, args.oracle, args.tag))
