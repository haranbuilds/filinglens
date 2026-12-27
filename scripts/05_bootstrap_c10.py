import json
from pathlib import Path

import numpy as np

from evals.grader import compute_retrieval_metrics, grade_numeric_answer, is_abstention

def _load_ckpt(path: Path) -> dict[str, dict]:
    out = {}
    for line in path.read_text("utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            out[r["key"]] = r
    return out

def _boot_paired(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, seed: int = 42) -> tuple[str, str]:
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(b), size=(n_boot, len(b)))
    b_means = b[idx].mean(axis=1)
    d_means = (b - a)[idx].mean(axis=1)
    b_lo, b_hi = np.percentile(b_means, [2.5, 97.5])
    d_lo, d_hi = np.percentile(d_means, [2.5, 97.5])
    return f"[{b_lo:.3f}, {b_hi:.3f}]", f"[{d_lo:+.3f}, {d_hi:+.3f}]"

def _load_trace_pages() -> dict[str, list[tuple[str, int]]]:
    import psycopg
    from app.config import settings
    with psycopg.connect(settings.database_url) as conn:
        cmap = {int(r[0]): (str(r[1]), int(r[2])) for r in conn.execute("SELECT chunk_id, doc_id, page FROM chunks").fetchall()}
        tmap = {}
        for tid, cids in conn.execute("SELECT trace_id, retrieved_ids FROM traces").fetchall():
            tmap[tid] = [cmap[c] for c in (cids or []) if c in cmap]
    return tmap

def main() -> None:
    trace_pages = _load_trace_pages()
    test_ids = json.loads(Path("evals/test_ids.json").read_text("utf-8"))["question_ids"]
    all_qs = {
        json.loads(l)["financebench_id"]: json.loads(l)
        for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    }
    unans_test = json.loads(Path("evals/unanswerables.json").read_text("utf-8"))["test"]

    c2 = _load_ckpt(Path("results/.ckpt_c2_baseline_test.jsonl"))
    c10 = _load_ckpt(Path("results/.ckpt_c10_final_test.jsonl"))

    r5_2, r5_10 = [], []
    mrr_2, mrr_10 = [], []
    num_2, num_10 = [], []
    fa_2, fa_10 = [], []

    for qid in test_ids:
        q = all_qs[qid]
        gold = {(ev["doc_name"], int(ev["evidence_page_num"])) for ev in q.get("evidence", [])}
        rec2 = c2[f"q:{qid}"]
        rec10 = c10[f"q:{qid}"]

        p2 = [(x[0], int(x[1])) for x in rec2.get("ret_pages", [])] or trace_pages.get(rec2.get("trace_id", ""), [])
        p10 = [(x[0], int(x[1])) for x in rec10.get("ret_pages", [])] or trace_pages.get(rec10.get("trace_id", ""), [])
        h2, rr2 = compute_retrieval_metrics(p2, gold, k=5)
        h10, rr10 = compute_retrieval_metrics(p10, gold, k=5)
        r5_2.append(float(h2))
        r5_10.append(float(h10))
        mrr_2.append(float(rr2))
        mrr_10.append(float(rr10))

        fa_2.append(float(is_abstention(rec2["pred"])))
        fa_10.append(float(is_abstention(rec10["pred"])))

        g2 = grade_numeric_answer(rec2["pred"], q["answer"], q["question"])
        g10 = grade_numeric_answer(rec10["pred"], q["answer"], q["question"])
        if g2 is not None and g10 is not None:
            num_2.append(float(g2))
            num_10.append(float(g10))

    ab_2, ab_10 = [], []
    for u in unans_test:
        key = f"u:{u['id']}"
        if key in c2 and key in c10:
            ab_2.append(float(is_abstention(c2[key]["pred"])))
            ab_10.append(float(is_abstention(c10[key]["pred"])))

    metrics = {
        "Page Recall@5 (n=99)": (np.array(r5_2), np.array(r5_10), True),
        "Page MRR (n=99)": (np.array(mrr_2), np.array(mrr_10), False),
        "Numeric Accuracy (n=71)": (np.array(num_2), np.array(num_10), True),
        "Answerable False Abstention Rate (n=99, lower=better)": (np.array(fa_2), np.array(fa_10), True),
        "Unanswerable Abstention Recall (paired n=20)": (np.array(ab_2), np.array(ab_10), True),
    }

    ci_table = {}
    for name, (a, b, is_pct) in metrics.items():
        b_ci, d_ci = _boot_paired(a, b, n_boot=10000, seed=42)
        if is_pct:
            c2_s = f"{int(a.sum())}/{len(a)} ({100*a.mean():.1f}%)"
            c10_s = f"{int(b.sum())}/{len(b)} ({100*b.mean():.1f}%)"
            del_s = f"{100*(b.mean()-a.mean()):+.1f}%"
        else:
            c2_s = f"{a.mean():.4f}"
            c10_s = f"{b.mean():.4f}"
            del_s = f"{(b.mean()-a.mean()):+.4f}"
        ci_table[name] = {
            "c2": c2_s,
            "c10": c10_s,
            "delta": del_s,
            "c10_ci95": b_ci,
            "delta_ci95": d_ci,
        }

    c10_path = Path("results/c10_final_test.json")
    c10_json = json.loads(c10_path.read_text("utf-8"))
    c10_json["counts"]["false_abstention_rate"] = f"{int(sum(fa_10))}/{len(fa_10)} ({100*np.mean(fa_10):.1f}%)"
    c10_json["bootstrap_95_ci"] = ci_table
    c10_path.write_text(json.dumps(c10_json, indent=2), "utf-8")

    c2_path = Path("results/c2_baseline_test.json")
    c2_json = json.loads(c2_path.read_text("utf-8"))
    c2_json["counts"]["false_abstention_rate"] = f"{int(sum(fa_2))}/{len(fa_2)} ({100*np.mean(fa_2):.1f}%)"
    c2_path.write_text(json.dumps(c2_json, indent=2), "utf-8")

    print("=== Paired 95% Bootstrap CIs (n=10,000, seed=42) ===")
    print(json.dumps(ci_table, indent=2))

if __name__ == "__main__":
    main()
