import hashlib
import json
from pathlib import Path

def _lf_sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()

def test_v2_frozen_split_hashes_and_zero_company_overlap():
    manifest = json.loads(Path("evals/test_v2_manifest.json").read_text("utf-8"))
    assert _lf_sha256(Path("evals/test_v2.jsonl")) == manifest["test_v2_jsonl_lf_sha256"]
    assert _lf_sha256(Path("evals/test_v2_unanswerables.json")) == manifest["test_v2_unanswerables_lf_sha256"]

    v2_cos = {
        json.loads(l)["company"].lower().strip()
        for l in Path("evals/test_v2.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    }
    fb_path = Path("data/financebench_open_source.jsonl")
    if fb_path.exists():
        fb_cos = {
            json.loads(l)["company"].lower().strip()
            for l in fb_path.read_text("utf-8").splitlines()
            if l.strip()
        }
        assert v2_cos.isdisjoint(fb_cos), f"Company overlap detected: {v2_cos & fb_cos}"
    assert len(v2_cos) == 15
