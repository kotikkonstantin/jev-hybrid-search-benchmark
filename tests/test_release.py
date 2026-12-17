"""Integrity assertions for the packaged evaluation. No network or API key."""

import json
import math
from statistics import mean

import pytest

from contribution.cookbooks.fiqa_hybrid.fiqa_hybrid import ndcg
from ranking import OUT, P, digest, read

pytestmark = pytest.mark.skipif(
    not (OUT / "summary.json").exists(), reason="no packaged report"
)


def test_fingerprints():
    summary = json.loads((OUT / "summary.json").read_text())
    for name, expected in summary["sha256"].items():
        assert digest(OUT / name) == expected
    from bench import fingerprints

    lock = json.loads((OUT / "freeze.json").read_text())
    assert fingerprints() == lock["sha256"]
    assert lock["selected"] == summary["choice"]


def test_scores_are_complete_and_disjoint():
    summary = json.loads((OUT / "summary.json").read_text())
    dev = read(OUT / "dev-pool.jsonl")
    test = read(OUT / "test-pool.jsonl")
    assert len(dev) == 500 and len(test) == 648
    assert dev.keys().isdisjoint(test)
    for split, pools in [("dev", dev), ("test", test)]:
        assert all(
            len(set(row["ids"])) == len(row["ids"]) == P["candidates"]
            for row in pools.values()
        )
        for method in (
            ["cross", *P["prompts"]]
            if split == "dev"
            else ["cross", summary["choice"]["prompt"]]
        ):
            scores = read(OUT / f"{split}-{method}.jsonl")
            assert pools.keys() == scores.keys()
            for record in scores.values():
                assert len(record["scores"]) == P["candidates"]
                assert all(map(math.isfinite, record["scores"]))
                if method != "cross":
                    assert record["model"] == P["model"]
                    assert record["tokens"] > 0
                    assert all(0 <= s <= 1 for s in record["scores"])


def test_cookbook_matches_all_published_scores():
    summary = json.loads((OUT / "summary.json").read_text())
    from contribution.cookbooks.fiqa_hybrid.fiqa_hybrid import CACHE

    data = json.loads(CACHE.read_text())
    assert len(data["rows"]) == summary["test"]["queries"]
    for i, method in enumerate(["pool", "cross", "jev", "filter"]):

        def score(row, system=method):
            if system == "pool":
                return ndcg(row, [0] * len(row["ids"]))
            if system == "filter":
                return ndcg(row, row["jev"], data["cutoff"])
            return ndcg(row, row[system])

        assert mean(map(score, data["rows"])) == pytest.approx(
            summary["test"]["stats"][i]["ndcg"], abs=1e-12
        )
