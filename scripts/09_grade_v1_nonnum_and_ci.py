import asyncio
import json
from pathlib import Path
import httpx

from app.config import settings
from evals.grader import grade_numeric_answer, is_abstention

def clopper_pearson_95(k: int, n: int) -> str:
    if k == n and n > 0:
        lo = (0.025) ** (1.0 / n)
        return f"[{lo:.3f}, 1.000] (exact binomial)"
    return "[0.000, 1.000]"

async def judge_one(client: httpx.AsyncClient, question: str, gold: str, cand: str) -> bool:
    if not cand or is_abstention(cand):
        return False
    prompt = (
        "You are a strict financial audit judge. Does the Candidate Answer accurately state "
        "the core factual conclusion of the Reference Answer without contradiction?\n"
        f"Question: {question}\nReference Answer: {gold}\nCandidate Answer: {cand}\n"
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

async def main() -> None:
    all_qs = {
        json.loads(l)["financebench_id"]: json.loads(l)
        for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    }
    test_ids = json.loads(Path("evals/test_ids.json").read_text("utf-8"))["question_ids"]
    nonnum_qs = [
        all_qs[qid] for qid in test_ids
        if grade_numeric_answer(all_qs[qid]["answer"], all_qs[qid]["answer"], all_qs[qid]["question"]) is None
    ]

    runs = [
        ("results/c2_baseline_test.json", "results/.ckpt_c2_baseline_test.jsonl"),
        ("results/c10_final_test.json", "results/.ckpt_c10_final_test.jsonl"),
        ("results/v2_xbrl_retry_dev_v2.json", "results/.ckpt_v2_xbrl_retry_dev_v2.jsonl"),
    ]
    async with httpx.AsyncClient(timeout=60.0) as client:
        for json_p, ckpt_p in runs:
            jp, cp = Path(json_p), Path(ckpt_p)
            if not jp.exists() or not cp.exists():
                continue
            jd = json.loads(jp.read_text("utf-8"))
            if "Pending" not in str(jd["counts"].get("non_numeric_accuracy", "Pending")):
                continue
            ckpt = {json.loads(l)["key"]: json.loads(l) for l in cp.read_text("utf-8").splitlines() if l.strip()}
            hits = 0
            for q in nonnum_qs:
                cand = ckpt.get(f"q:{q['financebench_id']}", {}).get("pred", "")
                hits += int(await judge_one(client, q["question"], q["answer"], cand))
            jd["counts"]["non_numeric_accuracy"] = f"{hits}/{len(nonnum_qs)} ({100*hits/len(nonnum_qs):.1f}%)"
            jd["non_numeric_judge_model"] = settings.llm_model_id
            jp.write_text(json.dumps(jd, indent=2), "utf-8")
            print(f"Graded {json_p}: {jd['counts']['non_numeric_accuracy']}", flush=True)

    for fname, n_unans, val_key, ci_key in [
        ("results/v2_final_test_v2.json", 25, "final_v2", "final_ci95"),
        ("results/c10_final_test.json", 20, "c10", "c10_ci95"),
    ]:
        p = Path(fname)
        if not p.exists():
            continue
        d = json.loads(p.read_text("utf-8"))
        for k, row in d.get("bootstrap_95_ci", {}).items():
            if str(row.get("delta", "")).endswith("%"):
                row["delta"] = row["delta"][:-1] + " pp"
            if "Unanswerable" in k and f"{n_unans}/{n_unans}" in str(row.get(val_key, "")):
                row[ci_key] = clopper_pearson_95(n_unans, n_unans)
                if row.get("delta_ci95") == "[+0.000, +0.000]":
                    row["delta_ci95"] = "N/A"
        d["non_numeric_judge_model"] = settings.llm_model_id
        p.write_text(json.dumps(d, indent=2), "utf-8")
    print("Updated exact Clopper-Pearson 95% CIs and 'pp' units!")

if __name__ == "__main__":
    asyncio.run(main())
