import importlib.util
import json
import re
from pathlib import Path

def _pct(metric_str: str) -> float:
    m = re.search(r"\(([\d\.]+)%\)", metric_str)
    assert m is not None, f"Malformed metric string: {metric_str}"
    return float(m.group(1))

def test_all_result_jsons_record_reproducibility_metadata():
    files = [f for f in sorted(Path("results").glob("c*.json")) if "per_question" not in f.name]
    assert len(files) >= 6
    locked_models = set()
    for fp in files:
        data = json.loads(fp.read_text("utf-8"))
        assert len(data["git_sha"]) >= 7
        assert data["temperature"] == 0.0
        assert len(data["prompt_hash"]) == 64
        assert "max_tokens" in data["chunk_config"]
        locked_models.add((data["llm_model_id"], data["embedding_model_id"]))
    # Model & embedding IDs must never drift across commits!
    assert len(locked_models) == 1

def test_dev_quality_and_abstention_non_regression_gate():
    c2 = json.loads(Path("results/c2_baseline_dev.json").read_text("utf-8"))["counts"]
    c8 = json.loads(Path("results/c9_verified_hybrid_dev.json").read_text("utf-8"))["counts"]

    assert _pct(c8["page_recall_at_5"]) >= _pct(c2["page_recall_at_5"]) + 30.0
    assert float(c8["page_mrr"]) >= float(c2["page_mrr"]) + 0.25
    assert _pct(c8["numeric_accuracy"]) >= _pct(c2["numeric_accuracy"]) + 30.0
    assert _pct(c8["abstention_recall"]) >= 90.0

def test_readme_is_strictly_script_generated_from_results():
    spec = importlib.util.spec_from_file_location("render_readme", "scripts/04_render_readme.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    expected = mod.build_readme()
    actual = Path("README.md").read_text("utf-8")
    assert actual.replace("\r\n", "\n") == expected.replace("\r\n", "\n"), "README.md drifted from results/*.json! Run scripts/04_render_readme.py"
