"""Download only pinned public data, tokenizers and ONNX weights."""

import hashlib
import subprocess
from pathlib import Path

CACHE = Path("cache")
FIQA = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/fiqa.zip"
MODELS = {
    "dense": "sentence-transformers/all-MiniLM-L6-v2/resolve/1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
    "cross": "cross-encoder/ms-marco-MiniLM-L6-v2/resolve/233902d25c440f23af6f7d6e94d2946bac0bee0a",
}


CHECKSUMS = {
    "dense/tokenizer.json": "be50c3628f2bf5bb5e3a7f17b1f74611b2561a3a27eeab05e5aa30f411572037",
    "dense/model_qint8_arm64.onnx": "4278337fd0ff3c68bfb6291042cad8ab363e1d9fbc43dcb499fe91c871902474",
    "cross/tokenizer.json": "d241a60d5e8f04cc1b2b3e9ef7a4921b27bf526d9f6050ab90f9267a1f9e5c66",
    "cross/model_qint8_arm64.onnx": "3573b6b9593cb2f75987a31815d409ca3dd8808629118fd20451bb1a5d90cec7",
}


def download(url, target, digest=None):
    target.parent.mkdir(exist_ok=True, parents=True)
    if not target.exists():
        tmp = target.with_suffix(".part")
        subprocess.run(
            ["curl", "-fLsS", "--retry", "3", url, "-o", str(tmp)], check=True
        )
        tmp.replace(target)
    sha = hashlib.sha256(target.read_bytes()).hexdigest()
    if digest and digest != sha:
        raise ValueError(f"Checksum mismatch for {target}")
    print(target, sha, flush=True)


if __name__ == "__main__":
    download(
        FIQA,
        CACHE / "fiqa.zip",
        "32c7df99ed21252fdfb2cf3f5673502a8d245ee0c44c4a133570d92ce2b3ad02",
    )
    for name, path in MODELS.items():
        for file in ["tokenizer.json", "onnx/model_qint8_arm64.onnx"]:
            download(
                f"https://huggingface.co/{path}/{file}",
                CACHE / name / Path(file).name,
                CHECKSUMS[name + "/" + Path(file).name],
            )
