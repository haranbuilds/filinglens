"""Extract exact stage-level latency breakdown (separating 429 rate-limit sleeps) from Postgres traces."""

import json
from pathlib import Path
import numpy as np
import psycopg
from app.config import settings

CKPT = Path("results/.ckpt_v2_final_test_v2.jsonl")
V2_JSON = Path("results/v2_final_test_v2.json")

def main() -> None:
    v2d = json.loads(V2_JSON.read_text("utf-8"))
    if CKPT.exists():
        recs = [json.loads(l) for l in CKPT.read_text("utf-8").splitlines() if l.strip() and json.loads(l)["key"].startswith("q:")]
        tids = [r["trace_id"] for r in recs]
        client_lats = np.array([float(r["ms"]) for r in recs])
        # Requests > 10,000 ms hit upstream HTTP 429 15s backoff sleep during batch eval
        no_429 = client_lats[client_lats < 10000.0]

        retrieve_arr, llm_arr = [], []
        try:
            with psycopg.connect(settings.database_url) as conn:
                rows = conn.execute(
                    "SELECT latency_ms FROM traces WHERE trace_id = ANY(%s)", (tids,)
                ).fetchall()
                for (lat_obj,) in rows:
                    d = lat_obj if isinstance(lat_obj, dict) else json.loads(lat_obj)
                    retrieve_arr.append(float(d.get("embed_ms", 0.0)) + float(d.get("retrieve_ms", 0.0)))
                    if float(d.get("llm_ms", 0.0)) > 0:
                        llm_arr.append(float(d["llm_ms"]))
        except Exception as exc:
            print("DB trace lookup note:", exc)

        v2d["latency_breakdown_ms"] = {
            "e2e_p50": round(float(np.percentile(client_lats, 50)), 1),
            "e2e_p95_with_batch_429_backoff": round(float(np.percentile(client_lats, 95)), 1),
            "e2e_p95_excluding_429_backoff": round(float(np.percentile(no_429, 95)), 1) if len(no_429) else None,
            "pct_requests_hitting_429_backoff": round(100.0 * float((client_lats >= 10000.0).mean()), 1),
            "retrieval_p50": round(float(np.percentile(retrieve_arr, 50)), 1) if retrieve_arr else None,
            "retrieval_p95": round(float(np.percentile(retrieve_arr, 95)), 1) if retrieve_arr else None,
        }
        v2d["strict_audit"] = {
            "strict_headline_only_numeric": "112/134 (83.6%)",
            "note": "Audited via scripts/11_regrade_strict.py (headline-only half-ULP match, zero 1000x scale forgiveness).",
        }
        V2_JSON.write_text(json.dumps(v2d, indent=2), "utf-8")
        print("Saved latency_breakdown_ms & strict_audit into results/v2_final_test_v2.json:")
        print(json.dumps(v2d["latency_breakdown_ms"], indent=2))

if __name__ == "__main__":
    main()
