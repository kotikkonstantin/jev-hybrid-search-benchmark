# Add a replayable FiQA hybrid search cookbook

This example asks whether a per-passage Noul judgment can improve hybrid retrieval over the same 30 candidates as a small cross-encoder. It complements the CLERC example by using BM25 plus dense retrieval, a learned reranking baseline and a distinct development split.

* The Python file and notebook replay all test rankings with no key, network access or ML runtime.
* An optional live example uses one dev query, one request and 30 questions. The test replay stays unchanged.
* No query or passage text is redistributed. The cache includes IDs, positive counts, hit positions, logits and probabilities. The accompanying notice records the source, transformations and license.
* Eventum provided the Jev credits. This is an independent contribution.

## Review

Run `python cookbooks/fiqa_hybrid/fiqa_hybrid.py` from the repository root. The reference evaluation and reproducible retrieval pipeline are in [the benchmark repository](https://github.com/kotikkonstantin/jev-hybrid-search-benchmark).

If this repository is generated from an internal source, I am happy to submit the same example through the preferred channel.
