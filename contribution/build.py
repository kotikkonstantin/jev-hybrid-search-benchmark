"""Pack a small standalone replay bundle for the proposed cookbook."""

import json
from pathlib import Path

from bench import verify
from ranking import OUT, P, digest, read
from retrieval import labels

folder = Path(__file__).parent / "cookbooks" / "fiqa_hybrid"


def pack(split, choice):
    pools, cross, jev = [
        read(OUT / f"{split}-{name}.jsonl")
        for name in ("pool", "cross", choice["prompt"])
    ]
    for q, gold in labels(split).items():
        ids = pools[q]["ids"]
        yield dict(
            qid=q,
            ids=ids,
            hits=[i for i, d in enumerate(ids) if d in gold],
            positives=len(gold),
            cross=cross[q]["scores"],
            jev=jev[q]["scores"],
        )


def build():
    choice = verify()
    data = dict(
        model=P["model"],
        cutoff=choice["cutoff"],
        prompt=P["prompts"][choice["prompt"]],
        sha256=digest(Path("cache/fiqa.zip")),
        demo=next(pack("dev", choice)),
        rows=list(pack("test", choice)),
    )
    (folder / "fiqa_hybrid_cache.json").write_text(
        json.dumps(data, separators=(",", ":")) + "\n"
    )
    source = (folder / "fiqa_hybrid.py").read_text()
    cells = [
        dict(
            cell_type="markdown",
            metadata={},
            source=[
                "# Ranking FiQA with Jev and a cross-encoder\n",
                "Run from this folder. Replay uses saved scores and needs no key. The last cell is optional and sends one dev query to TypeSafe.",
            ],
        ),
        dict(
            cell_type="code",
            execution_count=None,
            outputs=[],
            metadata={},
            source=source.split("if __name__")[0]
            .replace("Path(__file__).with_name", "Path")
            .replace("import argparse\n", "")
            .rstrip()
            .splitlines(keepends=True),
        ),
        dict(
            cell_type="code",
            execution_count=None,
            outputs=[],
            metadata={},
            source=["data = json.loads(CACHE.read_text())\n", "replay(data)"],
        ),
        dict(
            cell_type="code",
            execution_count=None,
            outputs=[],
            metadata={},
            source=[
                "# Optional, install typesafe-sdk and set TYPESAFE_API_KEY first.\n",
                '# sample = data["demo"]\n',
                "# print(ndcg(sample, live_example(data, sample)))",
            ],
        ),
    ]
    (folder / "fiqa_hybrid.ipynb").write_text(
        json.dumps(
            dict(nbformat=4, nbformat_minor=4, metadata={}, cells=cells), indent=1
        )
        + "\n"
    )


if __name__ == "__main__":
    build()
