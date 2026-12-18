"""The public benchmark is reproducible from the small files under results."""

import hashlib
import json

import pytest

from chronicler.evaluation.replay import (
    GENERATION_DIR,
    PROVOCATIONS_FILE,
    RESULTS_DIR,
    load_records,
    recompute,
)


def test_vector_metrics_follow_from_the_saved_rankings():
    values = recompute()["retrieval"]["vector"]
    assert values["n"] == 26
    assert values["recall@5"] == pytest.approx(0.6474, abs=1e-4)
    assert values["recall@10"] == pytest.approx(0.75)
    assert values["hit@10"] == pytest.approx(0.9615, abs=1e-4)
    assert values["MRR"] == pytest.approx(0.7010, abs=1e-4)


def test_all_four_generation_runs_recompute_without_flag_mismatches():
    generation = recompute()["generation"]
    assert generation["flash-high-d20"]["found_expected"] == 1.0
    assert generation["pro-high-d20"]["correct_refusals"] == 3
    assert generation["pro-low-d20"]["correct_refusals"] == 2
    assert generation["pro-low-d20"]["unverified_citations"] == 1
    assert generation["flash-high-d22"]["median_usd"] == pytest.approx(0.002802504)
    assert generation["flash-high-d22"]["median_s"] == pytest.approx(9.55)
    assert all(row["saved_flag_mismatches"] == 0 for row in generation.values())


def test_provocation_results_pass_the_stored_machine_checks():
    values = recompute()["provocations"]
    assert values == {"n": 10, "passed": 10, "all_checks": True,
                      "unverified_stored": 0}


def test_public_records_do_not_include_generated_prose_or_excerpts():
    record = json.loads(next(iter(GENERATION_DIR.glob("*.jsonl"))).read_text().splitlines()[0])
    assert "text" not in record["response"]
    assert "citations" not in record["response"]
    assert "question" not in record
    assert "source" not in record["response"]
    assert record["response"]["verdict"] in ("answered", "partial", "not_found", None)
    assert PROVOCATIONS_FILE.is_file()


def test_public_results_are_small_and_contain_no_original_answer_text():
    size = sum(path.stat().st_size for path in RESULTS_DIR.rglob("*") if path.is_file())
    assert size < 500_000
    assert len(load_records(GENERATION_DIR / "deepseek-flash-high.jsonl")) == 30


def test_manifest_hashes_match_every_listed_public_file():
    root = RESULTS_DIR.parent
    manifest = json.loads((RESULTS_DIR / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["source_commit"] == "8c3e578"
    for relative, expected in manifest["files"].items():
        assert hashlib.sha256((root / relative).read_bytes()).hexdigest() == expected

