# Reproducibility guide

Commands run at the repository root. Python 3.12 and curl are required for the full experiment. The measured environment was an Apple M2 Max with 32 GB RAM. Use an ARM64 Mac to match the ONNX configuration.

## Replay without a key

For an independent Python standard library calculation of nDCG@10 from saved positions, run the command below. This mode needs no packages, network or downloaded text.

```sh
python3 contribution/cookbooks/fiqa_hybrid/fiqa_hybrid.py
```

For a full audit, install the pinned environment. Download only the public FiQA archive for scoring. No API call or model download is needed for this path.

```sh
uv venv --python 3.12
source .venv/bin/activate
uv pip install -r requirements.txt
mkdir -p cache
curl -fsSL https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip -o cache/fiqa.zip
python -c "from fetch import CACHE, FIQA, download; download(FIQA, CACHE/'fiqa.zip', '32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02')"
python -m pytest -q
python bench.py verify
python report.py
python diagnostics.py
python figure.py
python -m contribution.build
git diff --exit-code -- results report.html contribution
```

Install the optional independent validator with `uv pip install pytrec-eval-terrier==0.5.11` and run `python verify_metrics.py`. It checks three metrics per query against trec_eval. Strictly decreasing synthetic scores preserve the precomputed order, including ties. Truncation to ten implements reciprocal rank at ten.

## New live experiment

Use a fresh copy and preserve the reference results. This path incurs API charges and sends public FiQA text to TypeSafe. No key is included. Supply TYPESAFE_API_KEY through a secret manager or a hidden terminal prompt. Do not paste it into a command line. Run these commands in Bash after setting up the environment above.

```bash
set -e
mv results reference-results
python fetch.py
python retrieval.py
python bench.py local-dev
read -rsp 'TypeSafe API key: ' TYPESAFE_API_KEY
export TYPESAFE_API_KEY
python bench.py dev
python bench.py freeze
python bench.py test
unset TYPESAFE_API_KEY
python report.py
python diagnostics.py
python figure.py
python -m contribution.build
```

Stage outputs are append-only JSON lines keyed by query ID. Rerun an interrupted stage with the same inputs. Do not run two writers for the same file. The test stage checks the frozen protocol and dev artifacts first. Avoid editing code or inputs during a run. Hashes protect the frozen design from accidental edits. They do not prove the absence of other experiments.

## Reading the records

* `*-pool.jsonl` stores query ID, ordered passage IDs, and retrieval milliseconds.
* `*-cross.jsonl` stores logits and elapsed milliseconds. `*-direct.jsonl` and `*-useful.jsonl` store the Jev probability vector, version, input tokens and duration.
* Each score at position i corresponds to the ID at position i in that query's pool. Always join by query ID. Async completion order varies.
* `freeze.json` holds the dev sweep, frozen choice, time and hashes. `summary.json` includes test hashes, intervals, costs and failure counts. The shared dev and test archive is downloaded before the experiment. Only dev judgments enter selection.
* `report.html` is generated from template.html. The bundled report is self-contained. Live repetitions have different timestamps and latencies, and probabilities can change. Review prices and hardware labels before reusing the template in a new environment.

To investigate any displayed query ID, run `python inspect_query.py 8` with the corresponding ID after downloading the archive. It prints the question, each system’s first result and the labeled positives. Text appears locally only.
