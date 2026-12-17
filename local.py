"""Use one fixed candidate file for every method."""

from time import perf_counter

import bm25s
import numpy as np

from ranking import OUT, P, append, read, rrf
from retrieval import CACHE, Encoder, labels, texts


def shortlist(scores):
    order = np.argsort(-scores, kind="stable")[: P["window"]]
    return order


def retrieve(split):
    path = OUT / f"{split}-pool.jsonl"
    seen = read(path)
    qids = labels(split)
    if seen.keys() == qids.keys():
        return
    corpus = texts("corpus")
    queries = texts("queries")
    docs = list(corpus)
    dense = Encoder("dense")
    vectors = np.load(CACHE / "index.npy")
    bm = bm25s.BM25(method="lucene", k1=1.5, b=0.75)
    bm.index(
        bm25s.tokenize(list(corpus.values()), show_progress=False), show_progress=False
    )

    def search(query):
        tokens = bm25s.tokenize([query], return_ids=False, show_progress=False)[0]
        scores = bm.get_scores(tokens) if tokens else np.zeros(len(docs))
        sparse = [docs[i] for i in shortlist(scores) if scores[i] > 0]
        sims = vectors @ dense([query])[0]
        semantic = [docs[i] for i in shortlist(sims)]
        return rrf(sparse, semantic)

    search("What is an index fund?")
    for q in qids:
        if q in seen:
            continue
        start = perf_counter()
        ids = search(queries[q])
        ms = 1000 * (perf_counter() - start)
        if len(ids) != P["candidates"]:
            raise ValueError("Incomplete shortlist")
        append(path, dict(qid=q, ids=ids, ms=ms))
    print("pools ready", split, len(qids), flush=True)


def cross(split):
    pools = read(OUT / f"{split}-pool.jsonl")
    if pools.keys() != labels(split).keys():
        raise ValueError("Missing queries")
    path = OUT / f"{split}-cross.jsonl"
    seen = read(path)
    model = Encoder("cross")
    corpus = texts("corpus")
    queries = texts("queries")
    model([("What is an index fund?", "A fund tracking an index.")])
    for i, (q, pool) in enumerate(pools.items()):
        if q in seen:
            continue
        start = perf_counter()
        pairs = [(queries[q], corpus[d]) for d in pool["ids"]]
        order = sorted(range(len(pairs)), key=lambda j: len(pairs[j][1]))
        logits = np.empty(len(pairs))
        for k in range(0, len(order), 8):
            batch = order[k : k + 8]
            logits[batch] = model([pairs[j] for j in batch])
        ms = 1000 * (perf_counter() - start)
        append(path, dict(qid=q, scores=logits.tolist(), ms=ms))
        if i % 50 == 0:
            print(split, "cross", i, round(ms), flush=True)
