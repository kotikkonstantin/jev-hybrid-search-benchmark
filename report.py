"""Recompute all numbers from saved scores and the public qrels. Never calls Jev."""

import json
from pathlib import Path

import numpy as np

from bench import LOCK, verify
from ranking import OUT, P, digest, metrics, rank, read
from retrieval import labels

NAMES = ["Hybrid", "Cross-encoder", "Jev", "Jev + filter"]


def contrast(delta):
    rng = np.random.default_rng(P["bootstrap"]["seed"])
    estimates = []
    for _ in range(P["bootstrap"]["replicates"] // 100):
        estimates.extend(rng.choice(delta, (100, len(delta))).mean(axis=1))
    low, high = np.percentile(estimates, [2.5, 97.5])
    return dict(
        delta=float(delta.mean()),
        low=float(low),
        high=float(high),
        wins=int(sum(delta > 0)),
        ties=int(sum(delta == 0)),
        losses=int(sum(delta < 0)),
    )


def times(values):
    return dict(
        zip(("p50", "p95"), map(float, np.percentile(values, [50, 95])), strict=True)
    )


def analyze(split, choice):
    gold = labels(split)
    pools, ce, jev = [
        read(OUT / f"{split}-{n}.jsonl") for n in ("pool", "cross", choice["prompt"])
    ]
    if not pools.keys() == ce.keys() == jev.keys() == gold.keys():
        raise ValueError("Query sets differ")
    rows = []
    for q, g in gold.items():
        ids = pools[q]["ids"]
        j = jev[q]
        scores = j["scores"]
        if len(ids) != P["candidates"] or len(set(ids)) != len(ids):
            raise ValueError("Bad pool")
        if (
            j["model"] != P["model"]
            or j["tokens"] <= 0
            or not all(0 <= v <= 1 for v in scores)
        ):
            raise ValueError("Invalid Jev response")
        ordered = [
            ids,
            rank(ids, ce[q]["scores"]),
            rank(ids, scores),
            rank(ids, scores, choice["cutoff"]),
        ]
        ms = [pools[q]["ms"], ce[q]["ms"], j["ms"]]
        if not all(0 < v < 1e7 for v in ms):
            raise ValueError("Invalid timing")
        rows.append(
            dict(
                q=q,
                n=len(g),
                in_pool=len(g.intersection(ids)),
                kept=len(ordered[3]),
                kept_hits=len(g.intersection(ordered[3])),
                first=[
                    next((i for i, d in enumerate(o, 1) if d in g), None)
                    for o in ordered
                ],
                quality=[metrics(o, g) for o in ordered],
                ms=ms,
                tokens=j["tokens"],
            )
        )
    a = np.array([r["quality"] for r in rows])
    timings = np.array([r["ms"] for r in rows])
    stats = []
    for i, name in enumerate(NAMES):
        idx = min(i, 2)
        stage = timings[:, idx]
        total = stage if not i else stage + timings[:, 0]
        ndcg, mrr, recall = a[:, i, :].mean(axis=0)
        stats.append(
            dict(
                name=name,
                ndcg=ndcg,
                mrr=mrr,
                recall=recall,
                stage=times(stage),
                total=times(total),
                top1=sum(r["first"][i] == 1 for r in rows),
            )
        )
    tokens = sum(r["tokens"] for r in rows)
    return dict(
        queries=len(rows),
        stats=stats,
        contrasts={
            f"{NAMES[i]} vs {NAMES[j]}": contrast(a[:, i, 0] - a[:, j, 0])
            for i, j in [(2, 1), (2, 0), (1, 0), (3, 2), (3, 1)]
        },
        tokens=tokens,
        usd_per_query={
            label: tokens / len(rows) * rate / 1e6
            for label, rate in P["usd_per_million"].items()
        },
        missed=sum(r["in_pool"] == 0 for r in rows),
        recall30=float(np.mean([r["in_pool"] / r["n"] for r in rows])),
        kept=sum(r["kept"] for r in rows) / len(rows),
        empty=sum(r["kept"] == 0 for r in rows),
        lost_positives=sum(r["in_pool"] - r["kept_hits"] for r in rows),
        available_positives=sum(r["in_pool"] for r in rows),
        rescued=sum(
            bool(r["first"][2] and r["first"][2] <= 10) and (r["first"][1] or 31) > 10
            for r in rows
        ),
        displaced=sum(
            bool(r["first"][1] and r["first"][1] <= 10) and (r["first"][2] or 31) > 10
            for r in rows
        ),
    ), rows


def main():
    choice = verify()
    dev, _ = analyze("dev", choice)
    test, rows = analyze("test", choice)
    dev_tokens = sum(
        r["tokens"]
        for prompt in P["prompts"]
        for r in read(OUT / f"dev-{prompt}.jsonl").values()
    )
    summary = dict(
        choice=choice,
        dev=dev,
        test=test,
        dev_tokens_all=dev_tokens,
        sha256={p.name: digest(p) for p in sorted(OUT.glob("test-*.jsonl"))},
    )
    (OUT / "summary.json").write_text(
        json.dumps(summary, indent=2, allow_nan=False) + "\n"
    )
    payload = json.dumps(
        dict(summary=summary, rows=rows, grid=json.loads(LOCK.read_text())["grid"]),
        separators=(",", ":"),
        allow_nan=False,
    )
    html = (
        Path("template.html")
        .read_text()
        .replace("/*PAYLOAD*/", payload.replace("<", r"\u003c"))
    )
    Path("report.html").write_text(html)
    print(json.dumps(test, indent=2))


if __name__ == "__main__":
    main()
