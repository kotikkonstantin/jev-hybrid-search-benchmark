"""Freeze development choices before processing test queries."""

import argparse
import asyncio
import json
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean

from jev import run
from local import cross, retrieve
from ranking import OUT, P, digest, metrics, rank, read
from retrieval import labels

LOCK = OUT / "freeze.json"


def fingerprints():
    return {
        str(path): digest(path)
        for path in [
            Path(x)
            for x in (
                "protocol.json",
                "fetch.py",
                "retrieval.py",
                "local.py",
                "ranking.py",
                "jev.py",
                "bench.py",
                "requirements.txt",
            )
        ]
        + sorted(OUT.glob("dev-*.jsonl"))
    }


def choose(trials):
    # Dropping a suffix cannot improve DCG. Optimize the downstream
    # passage count under a predeclared dev quality constraint instead.
    top = max((t for t in trials if t["cutoff"] == 0), key=lambda t: t["ndcg"])
    return max(
        (
            t
            for t in trials
            if t["prompt"] == top["prompt"]
            and t["ndcg"] >= top["ndcg"] - P["tolerance"]
        ),
        key=lambda t: t["cutoff"],
    )


def select():
    gold = labels("dev")
    pools = read(OUT / "dev-pool.jsonl")
    if pools.keys() != gold.keys():
        raise ValueError("Missing dev queries")
    trials = []
    for prompt in P["prompts"]:
        rows = read(OUT / f"dev-{prompt}.jsonl")
        if rows.keys() != gold.keys():
            raise ValueError("Missing dev scores")
        for cutoff in P["cutoffs"]:
            ranked = {q: rank(pools[q]["ids"], rows[q]["scores"], cutoff) for q in gold}
            trials.append(
                dict(
                    prompt=prompt,
                    cutoff=cutoff,
                    ndcg=mean(metrics(ranked[q], gold[q])[0] for q in gold),
                    kept=mean(map(len, ranked.values())),
                )
            )
    best = choose(trials)
    return dict(selected=best, grid=trials)


def freeze():
    if list(OUT.glob("test-*")):
        raise RuntimeError("Test files already exist")
    if read(OUT / "dev-cross.jsonl").keys() != labels("dev").keys():
        raise ValueError("Incomplete dev baseline")
    result = select()
    with LOCK.open("x") as f:
        json.dump(
            dict(
                utc=datetime.now(UTC).isoformat(),
                sha256=fingerprints(),
                **result,
            ),
            f,
            indent=2,
        )
    print("Frozen:", result["selected"])


def verify():
    saved = json.loads(LOCK.read_text())
    if saved["sha256"] != fingerprints() or select()["selected"] != saved["selected"]:
        raise RuntimeError("Frozen inputs changed")
    return saved["selected"]


def live(split, prompt):
    try:
        asyncio.run(run(split, prompt))
    except Exception as exc:
        raise SystemExit(
            f"Jev failed: {type(exc).__name__}, status {getattr(exc, 'status_code', None)}. Successful queries saved."
        ) from None


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "stage", choices=["local-dev", "dev", "freeze", "test", "verify"]
    )
    stage = parser.parse_args().stage
    if stage == "local-dev":
        retrieve("dev")
        cross("dev")
    elif stage == "dev":
        if LOCK.exists():
            raise SystemExit("Already frozen")
        retrieve("dev")
        for prompt in P["prompts"]:
            live("dev", prompt)
    elif stage == "freeze":
        freeze()
    elif stage == "verify":
        print(verify())
    else:
        choice = verify()
        retrieve("test")
        live("test", choice["prompt"])
        cross("test")
