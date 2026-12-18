# Jev and a cross-encoder for hybrid search on FiQA

**Konstantin Kotik** · 17 December 2026 · [Method](METHOD.md) · [Reproduce](REPRODUCE.md) · [Interactive report](report.html) · [Results JSON](results/summary.json)

Can independent yes/no judgments improve the order of financial search results? Both rerankers scored **the same 30 passages per query** from hybrid retrieval. Each method scored 19,440 query–passage pairs across 648 test queries.

| Reranker | Exact model | Candidates scored per query |
| --- | --- | ---: |
| Cross-encoder | [`cross-encoder/ms-marco-MiniLM-L6-v2`](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2/tree/233902d25c440f23af6f7d6e94d2946bac0bee0a) · INT8 ONNX on CPU | 30 |
| TypeSafe Jev | `jev-1.16.0` · one request with 30 separate Noul questions | 30 |

Jev applies no cutoff during scoring. The filtered variant reuses all 30 scores and keeps passages with a probability of at least 0.40. To check the pairing, match each query ID in the [candidate lists](results/test-pool.jsonl) with its [cross-encoder logits](results/test-cross.jsonl) and [Jev probabilities](results/test-useful.jsonl). The scores follow the passage IDs in order.

**On 648 held-out queries, Jev scored 0.4802 nDCG@10, compared with 0.3777 for MiniLM.** The mean paired difference was +0.1025 (95% bootstrap interval [+0.0830, +0.1216]). Jev ranked better on 282 questions, tied on 275, and ranked worse on 91. This is one dataset and one cross-encoder configuration.

![Mean nDCG at ten on FiQA](quality.svg)

## Held-out results

| Ranking | nDCG@10 | MRR@10 | Recall@10 | Hit at 1 (count) | p50 ms | p95 ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Hybrid | 0.3414 | 0.4135 | 0.4197 | 207 | 11.8 | 15.2 |
| Cross-encoder | 0.3777 | 0.4475 | 0.4564 | 226 | 291.5 | 466.4 |
| Jev | 0.4802 | 0.5868 | 0.5195 | 330 | 326.6 | 518.0 |
| Jev + filter | 0.4760 | 0.5840 | 0.5134 | 329 | 326.6 | 518.0 |

Times add measured retrieval and scoring for each query before computing percentiles. The two Jev rows reuse identical calls. Download and open [report.html](report.html) locally to switch metrics, compare stages and inspect query-level differences.

**What changed?** Jev placed a labeled answer in the top ten on 59 queries where MiniLM missed. MiniLM did the same on 13 where Jev missed. On 151 queries neither had a labeled answer to work with. Mean candidate recall at 30 was 56.0%.

**How much can the application drop?** Keeping Jev scores of at least 0.40 retained 14.58 passages per query on average, a 51.4% reduction. Filtering removed 19 of 878 known positives in the pools and left 9 empty lists. Test nDCG@10 changed by -0.0042. This reduces the number of passages passed downstream. We did not measure answer generation or downstream token savings.

### Two disagreements

These examples illustrate large ranking changes in each direction. They were selected after evaluation.

* **Query 2443, international transfers.** The first labeled answer moved from hybrid rank 26 to rank 12 with MiniLM and rank 1 with Jev. MiniLM's top result discussed a different sending country.
* **Query 6278, debt consolidation for a parent.** MiniLM retained a labeled passage at rank 1. Jev's first labeled result was at rank 10. Its top choice discussed consolidation but had no positive label. Probabilities of 0.98 and 0.97 separated the two. Small score differences can matter when several passages look useful.

Run `python inspect_query.py 2443` or `python inspect_query.py 6278` after fetching the archive to see the passages and their IDs.

## Cost and response time

* Test usage was 5,339,180 reported input tokens across 648 successful responses, each with 30 Noul judgments. Estimated Jev cost per 1,000 queries was **$0.1730** at the December launch rate or **$0.3461** at the standard rate. [TypeSafe pricing](https://docs.typesafe.ai/models) lists $0.021 and $0.042 per million input tokens respectively. The launch rate ends December 31, 2026 UTC.
* Both dev prompts plus the single test pass used 13,178,488 reported input tokens, about $0.277 at the launch rate. This excludes setup probes and any unreported retries. **Eventum provided the credits.** These are price estimates. No invoice was used.
* Hybrid retrieval and MiniLM ran locally on an Apple M2 Max with zero API fees. Equipment and electricity are excluded. Raw scoring p50/p95 was 278.7/453.2 ms for MiniLM and 314.3/503.2 ms for Jev. Jev includes network time at up to six requests in flight. MiniLM processes one query at a time. The comparison describes these deployment choices.

## How to check the result

Replay the four nDCG scores from the bundled cache with Python 3.12. This needs no key, network or third-party packages.

```sh
python3 contribution/cookbooks/fiqa_hybrid/fiqa_hybrid.py
```

For a full audit, [recompute from BEIR judgments](REPRODUCE.md), compare with trec_eval and reproduce the figures. See the [notebook](contribution/cookbooks/fiqa_hybrid/fiqa_hybrid.ipynb) for an optional live dev example.

## Design decisions

1. Index 57,638 passages. Fuse the first 100 BM25 and 100 dense MiniLM results with reciprocal rank fusion. Store 30 unique IDs per query before reranking.
2. Run two question wordings on the 500-query dev split. The direct question scored 0.5041. Asking whether the passage helps, even partially, scored 0.5180. Select the latter, then choose the largest grid cutoff within 0.005 nDCG of its unfiltered score. The chosen cutoff scored 0.5143 on dev.
3. Freeze the [protocol](protocol.json), source hashes and [development results](results/freeze.json) before a single test pass. Score the same pools with both methods. Bootstrap paired differences over queries with 10,000 resamples. The registered primary comparison uses unfiltered Jev.
4. Publish numerical scores and IDs for replay. The [data notice](DATA_LICENSE.md) covers derived data. No original passage text, provider secrets or model weights are included.

## Where the comparison can mislead

* **Input length.** The cross-encoder truncated 1,199 of 19,440 pairs, including 76 known positives. Jev received full passages. Among the 153 queries for which every pair fit, the mean Jev minus MiniLM difference was +0.0915. This [exploratory slice](results/diagnostics.json) does not isolate the causal effect of truncation.
* **Labels.** FiQA relevance judgments are incomplete. A useful unjudged answer counts as a miss. The experiment measures retrieval against recorded judgments, not financial correctness.
* **Generalization.** The cross-encoder uses quantized weights without FiQA tuning. Jev wording was chosen on dev. Training overlap for the hosted model is unknown. Intervals capture sampling variation over questions, not model drift, hardware variation or the effects of tuning.
* **Disclosure.** Konstantin Kotik conducted the benchmark with assistance from OpenAI Codex for implementation, execution and analysis. Eventum supplied TypeSafe credits. This independent implementation is not an official TypeSafe release.

## Sources and reuse

[BEIR](https://github.com/beir-cellar/beir) · [FiQA](https://sites.google.com/view/fiqa/) · [TypeSafe reranking guide](https://docs.typesafe.ai/cookbooks/rerank_typesafe) · [Model versions](https://docs.typesafe.ai/changelog) · [MiniLM encoder](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [MiniLM cross-encoder](https://huggingface.co/cross-encoder/ms-marco-MiniLM-L6-v2)

Original software is covered by [MIT](LICENSE). Derived data are under [CC BY-SA 4.0](DATA_LICENSE.md). See [CITATION.cff](CITATION.cff).
