import math
from types import SimpleNamespace as Obj

import pytest

from bench import choose
from jev import questions, unpack
from ranking import P, append, metrics, rank, read, rrf


def test_fusion_and_ties():
    assert rrf(["a", "b"], ["c", "b"]) == ["b", "a", "c"]
    assert rank(["a", "b", "c"], [0.2, 0.8, 0.8]) == ["b", "c", "a"]


def test_ndcg_uses_all_labels():
    score, rr, rec = metrics(["wrong", "ok"], {"ok", "missing"})
    assert score == pytest.approx((1 / math.log2(3)) / (1 + 1 / math.log2(3)))
    assert (rr, rec) == (0.5, 0.5)
    assert metrics(["ok"], {"ok"}) == (1, 1, 1)
    assert metrics(list(range(11)), {10}) == (0, 0, 0)


def test_threshold_does_not_backfill():
    assert rank(["a", "b"], [0.1, 0.5], 0.5) == ["b"]
    assert metrics(rank(["a"], [0.1], 0.2), {"a"}) == (0, 0, 0)


def test_quality_budget():
    trials = [
        dict(prompt=p, cutoff=c, ndcg=n)
        for p, c, n in [
            ("a", 0, 0.4),
            ("a", 0.1, 0.396),
            ("a", 0.5, 0.394),
            ("b", 0, 0.399),
        ]
    ]
    assert choose(trials) == trials[1]


def test_invalid_data():
    with pytest.raises(ValueError):
        metrics(["a", "a"], {"a"})
    with pytest.raises(ValueError):
        rank(["a"], [])
    with pytest.raises(ValueError):
        rank(["a"], [float("nan")])


def test_isolation_and_order():
    sent = questions(["first", "second"], "direct")
    assert "second" not in str(sent["p0"])
    r = Obj(
        model=P["model"],
        answers={"p1": Obj(noul=0.3), "p0": Obj(noul=0.2)},
        usage=Obj(input_tokens=45),
    )
    assert unpack(r, 2) == ([0.2, 0.3], 45)
    with pytest.raises(ValueError):
        unpack(r, 3)
    r.model = "unexpected"
    with pytest.raises(ValueError):
        unpack(r, 2)


def test_duplicate_record(tmp_path):
    path = tmp_path / "cache.jsonl"
    append(path, {"qid": "a"})
    append(path, {"qid": "a"})
    with pytest.raises(ValueError):
        read(path)
