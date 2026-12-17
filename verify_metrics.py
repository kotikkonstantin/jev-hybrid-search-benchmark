"""Optional independent comparison with NIST trec_eval via pytrec-eval-terrier."""

import json
from math import isclose
from pathlib import Path

import pytrec_eval

from ranking import OUT, metrics, rank, read
from retrieval import labels


def verify(split, method, cutoff=None):
    gold = labels(split)
    qrels = {q: {d: 1 for d in g} for q, g in gold.items()}
    pools = read(OUT / f"{split}-pool.jsonl")
    data = read(OUT / f"{split}-{method}.jsonl")
    if gold.keys() != pools.keys() or gold.keys() != data.keys():
        raise ValueError("Incomplete run")
    run = {}
    for q in gold:
        ids = pools[q]["ids"]
        if method != "pool":
            ids = rank(
                ids, data[q]["scores"], cutoff if cutoff is not None else -float("inf")
            )
        # Unique scores encode the exact stable order for the external evaluator.
        run[q] = {d: float(10 - i) for i, d in enumerate(ids[:10])}
    external = pytrec_eval.RelevanceEvaluator(
        qrels, {"ndcg_cut.10", "recall.10", "recip_rank"}
    ).evaluate(run)
    for q, docs in run.items():
        expected = metrics(list(docs), gold[q])
        if docs and q not in external:
            raise ValueError(f"Missing qid {q}")
        scores = external.get(q, {})
        for key, actual in zip(
            ("ndcg_cut_10", "recip_rank", "recall_10"), expected, strict=True
        ):
            if not isclose(scores.get(key, 0), actual, abs_tol=1e-12):
                raise ValueError(f"Mismatch for {q} {key}")
    print(split, method, cutoff, len(gold), "OK")


if __name__ == "__main__":
    choice = json.loads(Path("results/freeze.json").read_text())["selected"]
    for split in ("dev", "test"):
        for method in ("pool", "cross", choice["prompt"]):
            verify(split, method)
        verify(split, choice["prompt"], choice["cutoff"])
