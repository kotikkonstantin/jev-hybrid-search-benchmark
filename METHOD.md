# Protocol • FiQA

**Author** Konstantin Kotik · **Design date** 17 December 2026

Can independent passage judgments improve a hybrid ranking as much as a local MS MARCO cross-encoder? How much evidence can a probability cutoff remove? Eventum supplied Jev credits. The evaluation includes unsuccessful queries and does not depend on which system wins.

## Retrieval

1. Use the [BEIR FiQA archive](https://github.com/beir-cellar/beir) as distributed. Use query IDs with qrels in the official dev and test files. There is no fitting on train. Index the text of every corpus record once.
2. Retrieve up to 100 positive BM25 matches with bm25s Lucene scoring (k1 1.5, b 0.75, default English stop words). Separately take 100 highest cosine similarities to [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2), masked mean pooling, L2 normalization, 256 token cap. Break ties by corpus order.
3. Sum 1/(60 + one-based rank) for each list containing the document. Keep the first 30 unique IDs. Equal RRF scores preserve first encounter, sparse list first. Save this pool before reranking. No relevant document is injected.

## Paired scoring

* **Hybrid** uses the RRF order.
* **Cross-encoder** scores each query and passage pair with [ms-marco-MiniLM-L6-v2](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2), maximum 512 tokens. Sort pairs by character length for batches of eight, restore positions, then sort by descending logit. Both MiniLM models use the pinned ARM64 INT8 ONNX artifacts on CPU, with eight intra-op threads. Rankings may vary on different hardware.
* **Jev** uses the [official SDK](https://docs.typesafe.ai/sdk/python/) directly at api.typesafe.ai. Send the query once as state and each complete passage in a separate structured [Noul](https://docs.typesafe.ai/primitives/noul) question in one request per query. The code passes no relevance labels, retrieval scores or other passages in a question. Use the probability of yes, descending. Reject missing answers or a model mismatch. Use up to six concurrent queries and the SDK retry policy. There is no fallback.
* **Jev + filter** uses the same answers and drops probabilities strictly below the frozen threshold. No backfill. Both rerankers break ties by original RRF rank. A threshold saves downstream context, not Jev calls.

## Decision before test

Choose the wording with the higher mean unfiltered dev nDCG@10 (first wins ties). Dropping a suffix cannot improve DCG. For the winning prompt choose the largest listed threshold that loses at most **0.005 absolute dev nDCG@10** vs its unfiltered score. Report both. This is an engineering tolerance, not a claim of statistical equivalence. See [protocol.json](protocol.json) for the entire grid. Commit the freeze with source and dev hashes before scoring test. Reuse successful records after interruption. Never switch prompts based on test outcomes.

Primary contrast is **unfiltered Jev minus cross-encoder** on mean test nDCG@10. Show filtered results and the hybrid baseline separately. For binary labels discount by 1/log2(rank+1) and normalize by ideal top ten over all known positives for that query. Secondary metrics are first reciprocal rank within ten and fraction of all positives recovered within ten. Score empty rankings and candidate misses as zero. Treat unjudged documents as nonrelevant. Use paired percentile bootstrap intervals across queries (10,000 resamples, seed 1612) for the primary metric. Secondary contrasts are exploratory.

Measure wall time per query for warmed retrieval and local scoring, and client-observed Jev request time including serialization, network and SDK backoff after acquiring a concurrency slot. Record model outputs before final sorting. Exclude indexing, queueing before service and writing files. Estimate total time by adding each query's measured retrieval and scoring times. Compare service configurations, not intrinsic model speed. Local API charges are zero. Hardware, energy, indexing and eventual answer generation are excluded. Use reported input token counts for successful API responses and [published prices](https://docs.typesafe.ai/models) as of 17 December 2026. Report both promotional and standard rates, not an invoice.
