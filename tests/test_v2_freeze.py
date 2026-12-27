import hashlib
import json
from pathlib import Path

def test_v2_frozen_split_hashes_and_zero_company_overlap():
    manifest = json.loads(Path("evals/test_v2_manifest.json").read_text("utf-8"))
    assert hashlib.sha256(Path("evals/test_v2.jsonl").read_bytes()).hexdigest() == manifest["test_v2_jsonl_sha256"]
    assert hashlib.sha256(Path("evals/test_v2_unanswerables.json").read_bytes()).hexdigest() == manifest["test_v2_unanswerables_sha256"]
    assert hashlib.sha256(Path("evals/dev_v2_ids.json").read_bytes()).hexdigest() == manifest["dev_v2_ids_sha256"]

    fb_companies = {
        json.loads(l)["doc_name"].split("_20")[0].upper()
        for l in Path("data/financebench_open_source.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    }
    v2_companies = {
        json.loads(l)["ticker"].upper()
        for l in Path("evals/test_v2.jsonl").read_text("utf-8").splitlines()
        if l.strip()
    }
    assert fb_companies.isdisjoint(v2_companies), f"Company overlap: {fb_companies & v2_companies}"
