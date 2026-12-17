"""Quantify candidate coverage and the asymmetric token limit after evaluation."""

import json
from statistics import mean

from tokenizers import Tokenizer

from bench import verify
from ranking import OUT, metrics, rank, read
from retrieval import CACHE, labels, texts


def diagnose():
    choice = verify()
    tok = Tokenizer.from_file(str(CACHE / "cross/tokenizer.json"))
    tok.no_truncation()
    tok.no_padding()
    pools, cross, jev = [
        read(OUT / f"test-{name}.jsonl") for name in ("pool", "cross", choice["prompt"])
    ]
    gold = labels("test")
    corpus = texts("corpus")
    queries = texts("queries")
    groups = {}
    truncated = 0
    positives = 0
    for q, g in gold.items():
        ids = pools[q]["ids"]
        batch = tok.encode_batch([(queries[q], corpus[d]) for d in ids])
        long = [d for d, t in zip(ids, batch, strict=True) if len(t.ids) > 512]
        truncated += len(long)
        positives += len(g.intersection(long))
        ce = rank(ids, cross[q]["scores"])
        j = rank(ids, jev[q]["scores"])
        diff = metrics(j, g)[0] - metrics(ce, g)[0]
        for group in [
            "truncated" if long else "all_fit",
            "one_label" if len(g) == 1 else "multiple_labels",
            "covered" if set(ids) & g else "pool_miss",
        ]:
            groups.setdefault(group, []).append(diff)
    summary = dict(
        pairs_truncated=truncated,
        positives_truncated=positives,
        groups={g: dict(n=len(v), delta=mean(v)) for g, v in groups.items()},
    )
    print(json.dumps(summary, indent=2))
    (OUT / "diagnostics.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    diagnose()
