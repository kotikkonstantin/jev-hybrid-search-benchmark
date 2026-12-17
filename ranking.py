"""Ranking and metrics. All ties preserve input order."""

import json
import math
from pathlib import Path

P = json.loads(Path("protocol.json").read_text())
OUT = Path("results")
OUT.mkdir(exist_ok=True)


def rrf(*lists):
    scores = {}
    for rows in lists:
        for rank, doc in enumerate(rows, 1):
            scores[doc] = scores.get(doc, 0.0) + 1 / (P["rrf_k"] + rank)
    return sorted(scores, key=scores.get, reverse=True)[: P["candidates"]]


def rank(ids, scores, cutoff=-math.inf):
    if len(ids) != len(scores) or not all(map(math.isfinite, scores)):
        raise ValueError("Invalid score vector")
    order = sorted(range(len(ids)), key=scores.__getitem__, reverse=True)
    return [ids[i] for i in order if scores[i] >= cutoff]


def metrics(ids, gold):
    if not gold or len(ids) != len(set(ids)):
        raise ValueError("Invalid labels or duplicate documents")
    hits = [i for i, d in enumerate(ids[:10], 1) if d in gold]

    def dcg(ranks):
        return sum(1 / math.log2(i + 1) for i in ranks)

    return (
        dcg(hits) / dcg(range(1, min(len(gold), 10) + 1)),
        1 / hits[0] if hits else 0.0,
        len(hits) / len(gold),
    )


def read(path):
    rows = {}
    if path.exists():
        for line in path.read_text().splitlines():
            obj = json.loads(line)
            if obj["qid"] in rows:
                raise ValueError("Duplicate query")
            rows[obj["qid"]] = obj
    return rows


def append(path, obj):
    with path.open("a") as f:
        print(json.dumps(obj, allow_nan=False, separators=(",", ":")), file=f)


def digest(path):
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()
