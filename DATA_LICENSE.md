# Data and provenance

The source is [FiQA](https://sites.google.com/view/fiqa/) as distributed by [BEIR](https://github.com/beir-cellar/beir), Thakur et al., 2021. The [corpus and queries](https://huggingface.co/datasets/BeIR/fiqa) and [relevance judgments](https://huggingface.co/datasets/BeIR/fiqa-qrels) are listed under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). See the [license text](LICENSES/cc-by-sa-4.0.txt).

Konstantin Kotik, 2026, selected the top 30 documents per query by reciprocal rank fusion, converted judgments to hit positions and positive counts, and added MiniLM logits and Jev probabilities. The derived data in results/, report.html and fiqa_hybrid_cache.json retain CC BY-SA 4.0. No query or passage text is bundled. The optional live example downloads the original FiQA archive and sends one development query and its candidate texts to TypeSafe. Eventum supplied the Jev credits used to generate the scores.
