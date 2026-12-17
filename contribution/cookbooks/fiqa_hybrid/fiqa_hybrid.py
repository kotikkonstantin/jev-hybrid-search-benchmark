"""Rerank the same 30 search hits with Jev and a MiniLM cross-encoder.

Run python fiqa_hybrid.py for an offline replay of all saved test judgments.
Run python fiqa_hybrid.py --live to rescore one public example with TypeSafe.
The optional live example needs typesafe-sdk==0.7.6 and TYPESAFE_API_KEY.
"""

import argparse
import hashlib
import io
import json
import math
from pathlib import Path
from statistics import mean
from urllib.request import urlopen
from zipfile import ZipFile

CACHE = Path(__file__).with_name("fiqa_hybrid_cache.json")
URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"


def live_example(data, row):
    from typesafe_sdk import Noul, TypeSafeClient

    with urlopen(URL, timeout=90) as stream:
        archive = stream.read()
    if hashlib.sha256(archive).hexdigest() != data["sha256"]:
        raise ValueError("FiQA archive changed")
    with ZipFile(io.BytesIO(archive)) as z:

        def read(name, ids):
            with z.open(f"fiqa/{name}.jsonl") as stream:
                return {
                    r["_id"]: r["text"]
                    for r in map(json.loads, stream)
                    if r["_id"] in ids
                }

        query = read("queries", {row["qid"]})[row["qid"]]
        passages = read("corpus", set(row["ids"]))
    questions = {
        f"p{i}": Noul(instructions={"passage": passages[d], "question": data["prompt"]})
        for i, d in enumerate(row["ids"])
    }
    with TypeSafeClient(
        model=data["model"], base_url="https://api.typesafe.ai", timeout=60
    ) as client:
        response = client.system_one(state={"query": query}, questions=questions)
    if response.model != data["model"]:
        raise ValueError("Unexpected model")
    return [response.answers[name].noul for name in questions]


def ndcg(row, scores, cutoff=-math.inf):
    order = sorted(range(len(scores)), key=scores.__getitem__, reverse=True)
    kept = [i for i in order if scores[i] >= cutoff]
    gain = sum(
        1 / math.log2(rank + 2) for rank, i in enumerate(kept[:10]) if i in row["hits"]
    )
    ideal = sum(1 / math.log2(i + 2) for i in range(min(10, row["positives"])))
    return gain / ideal


def replay(data):
    for name in ("hybrid", "cross", "jev", "filtered"):

        def quality(row, method=name):
            if method == "hybrid":
                return ndcg(row, [0] * len(row["ids"]))
            if method == "filtered":
                return ndcg(row, row["jev"], data["cutoff"])
            return ndcg(row, row[method])

        print(f"{name:<10} nDCG@10 {mean(map(quality, data['rows'])):.5f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--live", action="store_true")
    args = parser.parse_args()
    data = json.loads(CACHE.read_text())
    replay(data)
    if args.live:
        example = data["demo"]
        print(
            "Separate dev example, live Jev nDCG@10",
            ndcg(example, live_example(data, example)),
        )
