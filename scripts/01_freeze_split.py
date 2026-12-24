import json
import random
from collections import Counter, defaultdict
from pathlib import Path

DATA_DIR = Path("data")
EVAL_DIR = Path("evals")

def freeze_split(target_dev: int = 50, seed: int = 20261222) -> None:
    EVAL_DIR.mkdir(parents=True, exist_ok=True)
    dev_file, test_file = EVAL_DIR / "dev_ids.json", EVAL_DIR / "test_ids.json"
    if dev_file.exists() or test_file.exists():
        print("Split already exists:", dev_file, test_file)
        return

    q_path = DATA_DIR / "financebench_open_source.jsonl"
    questions = [json.loads(l) for l in q_path.read_text(encoding="utf-8").splitlines() if l.strip()]

    by_company = defaultdict(list)
    global_types = Counter()
    for q in questions:
        comp = q["company"].strip()
        qtype = q.get("question_type", "unknown")
        by_company[comp].append({"id": q["financebench_id"], "type": qtype})
        global_types[qtype] += 1

    total_q = len(questions)
    target_ratios = {t: c / total_q for t, c in global_types.items()}
    companies = sorted(by_company.keys())

    best_score = float("inf")
    best_dev_comps = set()
    rng = random.Random(seed)

    for _ in range(500):
        shuffled = companies[:]
        rng.shuffle(shuffled)
        dev_comps = set()
        dev_count = 0
        dev_types = Counter()

        for c in shuffled:
            c_len = len(by_company[c])
            if abs((dev_count + c_len) - target_dev) <= abs(dev_count - target_dev) or dev_count < target_dev - 4:
                if dev_count + c_len <= target_dev + 4:
                    dev_comps.add(c)
                    dev_count += c_len
                    for item in by_company[c]:
                        dev_types[item["type"]] += 1

        if not (46 <= dev_count <= 54):
            continue

        l1_err = sum(abs((dev_types[t] / dev_count) - target_ratios[t]) for t in target_ratios)
        score = l1_err + abs(dev_count - target_dev) * 0.02
        if score < best_score:
            best_score = score
            best_dev_comps = dev_comps

    dev_ids = sorted(item["id"] for c in best_dev_comps for item in by_company[c])
    test_comps = set(companies) - best_dev_comps
    test_ids = sorted(item["id"] for c in test_comps for item in by_company[c])

    assert best_dev_comps.isdisjoint(test_comps)
    assert len(dev_ids) + len(test_ids) == total_q

    dev_file.write_text(json.dumps({
        "seed": seed, "count": len(dev_ids),
        "companies": sorted(best_dev_comps), "question_ids": dev_ids,
    }, indent=2) + "\n", encoding="utf-8")

    test_file.write_text(json.dumps({
        "seed": seed, "count": len(test_ids),
        "companies": sorted(test_comps), "question_ids": test_ids,
    }, indent=2) + "\n", encoding="utf-8")

    print(f"Split Frozen -> Dev: {len(best_dev_comps)} companies ({len(dev_ids)} Qs) | Test: {len(test_comps)} companies ({len(test_ids)} Qs)")

if __name__ == "__main__":
    freeze_split()
