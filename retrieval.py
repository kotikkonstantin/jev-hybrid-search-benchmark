"""FiQA and CPU-only MiniLM inference."""

import csv
import io
import json
from time import perf_counter
from zipfile import ZipFile

import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

from fetch import CACHE


def texts(name):
    with ZipFile(CACHE / "fiqa.zip") as z, z.open(f"fiqa/{name}.jsonl") as f:
        return {d["_id"]: d["text"] for d in map(json.loads, f)}


def labels(split):
    gold = {}
    with ZipFile(CACHE / "fiqa.zip") as z, z.open(f"fiqa/qrels/{split}.tsv") as f:
        rows = csv.reader(io.TextIOWrapper(f), delimiter="\t")
        next(rows)
        for q, d, grade in rows:
            if int(grade) != 1:
                raise ValueError("Expected binary positive labels")
            gold.setdefault(q, set()).add(d)
    return gold


class Encoder:
    def __init__(self, name):
        folder = CACHE / name
        self.tok = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.tok.enable_padding()
        self.tok.enable_truncation(max_length=256 if name == "dense" else 512)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 8
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.model = ort.InferenceSession(
            str(folder / "model_qint8_arm64.onnx"),
            sess_options=opts,
            providers=["CPUExecutionProvider"],
        )

    def __call__(self, batch):
        enc = self.tok.encode_batch(batch)
        feed = {
            name: np.asarray([getattr(e, attr) for e in enc], dtype=np.int64)
            for name, attr in [
                ("input_ids", "ids"),
                ("attention_mask", "attention_mask"),
                ("token_type_ids", "type_ids"),
            ]
        }
        out = self.model.run(None, feed)[0]
        if out.ndim == 2:
            return out[:, 0]
        pooled = np.einsum("btd,bt->bd", out, feed["attention_mask"].astype("float32"))
        return pooled / np.maximum(np.linalg.norm(pooled, axis=1, keepdims=True), 1e-12)


def index():
    start = perf_counter()
    corpus = list(texts("corpus").values())
    model = Encoder("dense")
    vectors = np.empty((len(corpus), 384), dtype="float32")
    order = sorted(range(len(corpus)), key=lambda i: len(corpus[i]))
    for i in range(0, len(order), 48):
        ids = order[i : i + 48]
        vectors[ids] = model([corpus[j] for j in ids])
        if i % 2400 == 0:
            print(i, len(order), round(perf_counter() - start, 1), flush=True)
    if not np.isfinite(vectors).all():
        raise ValueError("Invalid vector")
    np.save(CACHE / "index.npy", vectors)
    print("indexed", len(corpus), round(perf_counter() - start, 1))


if __name__ == "__main__":
    index()
