import argparse
import asyncio
import csv
import hashlib
import json
import random
import subprocess
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
import pymupdf

from app.chunker import compute_pipeline_hash
from app.config import settings
from evals.grader import (
    compute_retrieval_metrics,
    grade_numeric_answer,
    is_abstention,
)

SYSTEM_PROMPT = (
    "You are a precise financial filing analyst. Answer the question strictly using the provided "
    "SEC filing excerpts. State exact numbers and units when disclosed; if the answer is not in "
    "the excerpts, state that it is not disclosed in the provided context."
)
PROMPT_HASH = hashlib.sha256(SYSTEM_PROMPT.encode("utf-8")).hexdigest()


def get_git_sha() -> str:
    """Return the current Git commit SHA, or 'unknown' outside a Git repository."""
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
    except (subprocess.SubprocessError, OSError):
        return "unknown"


async def call_llm(
    client: httpx.AsyncClient,
    prompt: str,
) -> tuple[str, int, int, float]:
    """Call an OpenAI-compatible chat-completions endpoint with bounded retries."""
    started_at = time.perf_counter()
    last_error = "unknown error"

    for attempt in range(7):
        try:
            response = await client.post(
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
            last_error = str(exc)
            if attempt < 6:
                await asyncio.sleep(5.0 * (attempt + 1))
            continue

        if response.status_code in (429, 500, 502, 503, 504):
            last_error = f"HTTP {response.status_code}: {response.text[:200]}"
            base_wait = (
                15.0 * (attempt + 1)
                if response.status_code == 429
                else 5.0 * (attempt + 1)
            )
            try:
                wait_seconds = float(response.headers.get("retry-after", base_wait))
            except (TypeError, ValueError):
                wait_seconds = base_wait

            if attempt < 6:
                await asyncio.sleep(min(max(wait_seconds, 5.0) + 1.0, 65.0))
            continue

        response.raise_for_status()
        data = response.json()
        usage = data.get("usage") or {}
        choices = data.get("choices") or []
        answer = (
            choices[0].get("message", {}).get("content")
            if choices
            else ""
        ) or ""

        return (
            answer,
            int(usage.get("prompt_tokens", 0) or 0),
            int(usage.get("completion_tokens", 0) or 0),
            (time.perf_counter() - started_at) * 1000,
        )

    raise RuntimeError(f"LLM failed after 7 attempts: {last_error}")


async def post_query(
    client: httpx.AsyncClient,
    api_url: str,
    question: str,
) -> dict[str, Any]:
    """Query the local RAG API, retrying transient server/network failures."""
    last_response: httpx.Response | None = None

    for attempt in range(5):
        try:
            response = await client.post(
                f"{api_url.rstrip('/')}/query",
                json={"question": question, "top_k": 5},
            )
            last_response = response

            if response.status_code < 500:
                response.raise_for_status()
                return response.json()

        except httpx.HTTPError:
            if attempt == 4:
                raise

        if attempt < 4:
            await asyncio.sleep(6.0 * (attempt + 1))

    if last_response is not None:
        last_response.raise_for_status()

    raise RuntimeError("RAG API query failed without returning a response.")


def load_json(path: Path) -> Any:
    """Read a UTF-8 JSON file."""
    return json.loads(path.read_text(encoding="utf-8"))


async def run_split(
    split: str,
    api_url: str,
    oracle: bool = False,
) -> dict[str, Any]:
    """Run the C2 evaluation for one split and write reproducible artifacts."""
    if oracle and split != "dev":
        raise ValueError("Oracle evaluation is strictly restricted to the dev split.")

    split_data = load_json(Path(f"evals/{split}_ids.json"))
    target_ids = set(split_data["question_ids"])

    dataset_path = Path("data/financebench_open_source.jsonl")
    all_questions = [
        json.loads(line)
        for line in dataset_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    questions = [
        question
        for question in all_questions
        if question["financebench_id"] in target_ids
    ]

    unanswerables_by_split = load_json(Path("evals/unanswerables.json"))
    unanswerables = unanswerables_by_split[split]

    results_dir = Path("results")
    results_dir.mkdir(parents=True, exist_ok=True)

    run_name = "c2_oracle_dev" if oracle else f"c2_baseline_{split}"
    checkpoint_path = results_dir / f".ckpt_{run_name}.jsonl"

    cached: dict[str, dict[str, Any]] = {}
    if checkpoint_path.exists():
        for line in checkpoint_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                row = json.loads(line)
                cached[row["key"]] = row

    blind_rows: list[dict[str, Any]] = []
    per_question: list[dict[str, Any]] = []
    recalls: list[int] = []
    mrrs: list[float] = []
    numeric_hits: list[int] = []
    latencies: list[float] = []
    non_numeric_total = 0

    async with httpx.AsyncClient(
        timeout=httpx.Timeout(240.0, connect=15.0)
    ) as client:
        for index, question in enumerate(questions, start=1):
            question_id = question["financebench_id"]
            gold_answer = question["answer"]
            gold_pages = {
                (evidence["doc_name"], int(evidence["evidence_page_num"]))
                for evidence in question.get("evidence", [])
            }
            cache_key = f"q:{question_id}"

            if cache_key in cached:
                record = cached[cache_key]
                prediction = record["pred"]
                trace_id = record["trace_id"]
                hit = bool(record["hit"])
                reciprocal_rank = float(record["rr"])
                latency_ms = float(record["lat_ms"])
            else:
                if oracle:
                    pages_text: list[str] = []

                    for document_name, page_number in sorted(gold_pages):
                        pdf_path = Path("data/pdfs") / f"{document_name}.pdf"
                        with pymupdf.open(pdf_path) as pdf:
                            page_text = pdf[page_number].get_text("text")
                        pages_text.append(
                            f"[doc_id={document_name} | page={page_number}]\n{page_text}"
                        )

                    prompt = (
                        "Excerpts:\n\n"
                        + "\n\n---\n\n".join(pages_text)
                        + f"\n\nQuestion: {question['question']}"
                    )
                    (
                        prediction,
                        _prompt_tokens,
                        _completion_tokens,
                        latency_ms,
                    ) = await call_llm(client, prompt)

                    hit = True
                    reciprocal_rank = 1.0
                    trace_id = f"oracle_{question_id}"
                else:
                    started_at = time.perf_counter()
                    body = await post_query(client, api_url, question["question"])
                    latency_ms = (time.perf_counter() - started_at) * 1000

                    prediction = body["answer"]
                    trace_id = body["trace_id"]
                    retrieved_pages = [
                        (citation["doc_id"], int(citation["page"]))
                        for citation in body["citations"]
                    ]
                    hit, reciprocal_rank = compute_retrieval_metrics(
                        retrieved_pages,
                        gold_pages,
                        k=5,
                    )

                record = {
                    "key": cache_key,
                    "qid": question_id,
                    "trace_id": trace_id,
                    "pred": prediction,
                    "hit": int(hit),
                    "rr": reciprocal_rank,
                    "lat_ms": round(latency_ms, 2),
                }

                with checkpoint_path.open("a", encoding="utf-8") as checkpoint_file:
                    checkpoint_file.write(json.dumps(record) + "\n")

                await asyncio.sleep(4.2)

            recalls.append(int(hit))
            mrrs.append(float(reciprocal_rank))
            latencies.append(float(latency_ms))

            numeric_grade = grade_numeric_answer(prediction, gold_answer)
            if numeric_grade is None:
                non_numeric_total += 1

                if not oracle:
                    blind_rows.append(
                        {
                            "blind_id": hashlib.sha256(
                                f"c2_{split}_{question_id}".encode("utf-8")
                            ).hexdigest()[:10],
                            "question_id": question_id,
                            "question": question["question"],
                            "gold_answer": gold_answer,
                            "model_answer": prediction,
                            "grade": "",
                        }
                    )
            else:
                numeric_hits.append(int(numeric_grade))

            if split == "dev":
                per_question.append(
                    {
                        "question_id": question_id,
                        "trace_id": trace_id,
                        "recall_at_5": int(hit),
                        "rr": round(float(reciprocal_rank), 4),
                        "numeric_correct": numeric_grade,
                        "latency_ms": round(float(latency_ms), 1),
                    }
                )
                print(
                    f"[{index}/{len(questions)}] {question_id} | "
                    f"R@5={int(hit)} | Num={numeric_grade} | "
                    f"{latency_ms:.0f}ms",
                    flush=True,
                )
            elif index % 20 == 0 or index == len(questions):
                print(
                    f"[test progress] {index}/{len(questions)} completed...",
                    flush=True,
                )

        abstention_hits = 0

        if not oracle:
            for unanswerable_index, item in enumerate(unanswerables):
                unanswerable_id = item.get("id", unanswerable_index)
                cache_key = f"u:{unanswerable_id}"

                if cache_key in cached:
                    unanswerable_answer = cached[cache_key]["pred"]
                    unanswerable_trace_id = cached[cache_key]["trace_id"]
                else:
                    body = await post_query(client, api_url, item["question"])
                    unanswerable_answer = body["answer"]
                    unanswerable_trace_id = body["trace_id"]

                    record = {
                        "key": cache_key,
                        "trace_id": unanswerable_trace_id,
                        "pred": unanswerable_answer,
                    }
                    with checkpoint_path.open("a", encoding="utf-8") as checkpoint_file:
                        checkpoint_file.write(json.dumps(record) + "\n")

                    await asyncio.sleep(4.2)

                abstained = is_abstention(unanswerable_answer)
                if abstained:
                    abstention_hits += 1

                if split == "dev":
                    per_question.append(
                        {
                            "probe_id": unanswerable_id,
                            "trace_id": unanswerable_trace_id,
                            "abstained": abstained,
                        }
                    )

    if blind_rows:
        rng = random.Random(42)
        rng.shuffle(blind_rows)

        csv_name = (
            "non_numeric_blind_c2.csv"
            if split == "dev"
            else f"non_numeric_blind_c2_{split}.csv"
        )
        csv_path = results_dir / csv_name

        with csv_path.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.DictWriter(
                csv_file,
                fieldnames=[
                    "blind_id",
                    "question_id",
                    "question",
                    "gold_answer",
                    "model_answer",
                    "grade",
                ],
            )
            writer.writeheader()
            writer.writerows(blind_rows)

    recall_percent = (
        100.0 * sum(recalls) / len(recalls)
        if recalls
        else 0.0
    )
    numeric_percent = (
        100.0 * sum(numeric_hits) / len(numeric_hits)
        if numeric_hits
        else 0.0
    )
    abstention_percent = (
        100.0 * abstention_hits / len(unanswerables)
        if unanswerables
        else 0.0
    )

    summary: dict[str, Any] = {
        "git_sha": get_git_sha(),
        "split": split,
        "oracle": oracle,
        "llm_model_id": settings.llm_model_id,
        "embedding_model_id": settings.embedding_model_id,
        "reranker_model_id": settings.reranker_model_id,
        "temperature": 0.0,
        "chunk_config": {
            "max_tokens": settings.max_chunk_tokens,
            "pipeline_hash": compute_pipeline_hash(),
        },
        "prompt_hash": PROMPT_HASH,
        "counts": {
            "total_answerable": len(questions),
            "numeric_answerable": len(numeric_hits),
            "non_numeric_answerable": non_numeric_total,
            "page_recall_at_5": (
                f"{sum(recalls)}/{len(recalls)} ({recall_percent:.1f}%)"
                if recalls
                else "0/0 (N/A)"
            ),
            "page_mrr": round(float(np.mean(mrrs)), 4) if mrrs else 0.0,
            "numeric_accuracy": (
                f"{sum(numeric_hits)}/{len(numeric_hits)} ({numeric_percent:.1f}%)"
                if numeric_hits
                else "0/0 (N/A)"
            ),
            "abstention_recall": (
                f"{abstention_hits}/{len(unanswerables)} ({abstention_percent:.1f}%)"
                if not oracle and unanswerables
                else ("0/0 (N/A)" if not oracle else "N/A")
            ),
        },
        "latency_ms": {
            "p50": round(float(np.percentile(latencies, 50)), 1) if latencies else None,
            "p95": round(float(np.percentile(latencies, 95)), 1) if latencies else None,
        },
    }

    if split == "dev":
        summary["dev_items"] = per_question

    output_path = results_dir / f"{run_name}.json"
    output_path.write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\n=== Saved {output_path} ===")
    print(json.dumps(summary["counts"], indent=2))
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run the C2 FinanceBench retrieval and answer evaluation."
    )
    parser.add_argument(
        "--split",
        choices=["dev", "test"],
        required=True,
        help="Dataset split to evaluate.",
    )
    parser.add_argument(
        "--oracle",
        action="store_true",
        help="Run the gold-evidence oracle baseline (dev split only).",
    )
    parser.add_argument(
        "--api-url",
        default="http://localhost:8000",
        help="Base URL for the local RAG API.",
    )
    args = parser.parse_args()

    asyncio.run(
        run_split(
            split=args.split,
            api_url=args.api_url,
            oracle=args.oracle,
        )
    )


if __name__ == "__main__":
    main()
