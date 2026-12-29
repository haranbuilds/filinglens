import json
import re
from pathlib import Path

for ckpt in sorted(Path("results").glob(".ckpt_*.jsonl")):
    total_num, conflicts = 0, []
    for line in ckpt.read_text("utf-8").splitlines():
        if not line.strip():
            continue
        rec = json.loads(line)
        if not rec.get("key", "").startswith("q:"):
            continue
        pred = rec.get("pred", "")
        m = re.match(r"^\$?(-?\d+(?:\.\d+)?)(%?)\b.*?\((.+)\)\s*$", pred, re.S)
        if not m:
            continue
        total_num += 1
        head_val, pct, prose = float(m.group(1)), m.group(2), m.group(3)
        # Look for "resulting in X" or "is X%" or "equals X" inside LLM prose
        tail_nums = re.findall(r"(?:resulting in|equals|is|was)\s+\$?(-?\d[\d,]*(?:\.\d+)?)\s*(%|million|billion)?", prose, re.I)
        for tn, tu in tail_nums:
            tv = float(tn.replace(",", ""))
            if pct == "%" and tu == "%" and abs(tv - head_val) > 0.02:
                conflicts.append((rec["key"], head_val, tv, pred[:110]))
                break
    print(f"{ckpt.name:42s} | numeric_checked={total_num:3d} | prose_conflicts={len(conflicts)}")
    for c in conflicts[:3]:
        print(f"   -> {c[0]}: AST={c[1]}% vs LLM_prose={c[2]}% | {c[3]}")
