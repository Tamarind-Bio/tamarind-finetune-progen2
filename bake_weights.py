"""Download the three finetunable ProGen2 base models at image build time, outside /app, and verify them.

Run once by the Dockerfile (the runtime has no network):  python bake_weights.py /opt/progen2/models

Each model comes from the public Hugging Face repo hugohrban/progen2-<variant> at a pinned commit (licence on the Hub
card: BSD-3-Clause), and model.safetensors is checked against the sha256 the Hub reports for that commit. Only the files
the trainer and sampler read are fetched: the vendored vendor/progen2_finetuning/models/progen code replaces the
repo's own modeling_progen.py.
"""

from __future__ import annotations

import hashlib
import sys
from pathlib import Path

from huggingface_hub import hf_hub_download

# variant -> (repo id, commit, sha256 of model.safetensors at that commit). Read from the Hub API on 2026-12-01.
MODELS = {
    "progen2-small": (
        "hugohrban/progen2-small",
        "43237a0b733c6629226a079266d2985c9fdce9b7",
        "12b6d31fa3127e4c68ca488a322980e39cb3e1d406d6362d2d8fe273725bff79",
    ),
    "progen2-medium": (
        "hugohrban/progen2-medium",
        "6f022f76b5db11142dc8f446cfab111fe75422d6",
        "93ed2f0077b9b6c6aff0408bc13bf374b2897dbf31d926191a51e9803ea51215",
    ),
    "progen2-oas": (
        "hugohrban/progen2-oas",
        "f0ab248945b0b26023a294faefd93243cdaf16d7",
        "3f2ad5ebdf2cac723e259f41ff21b017de2fd7b9d80352ab7bbd7f48fb75f2ed",
    ),
}
FILES = ("config.json", "generation_config.json", "tokenizer.json", "model.safetensors")


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main(target: str) -> None:
    root = Path(target)
    for name, (repo, revision, expected) in MODELS.items():
        directory = root / name
        directory.mkdir(parents=True, exist_ok=True)
        for filename in FILES:
            hf_hub_download(repo_id=repo, filename=filename, revision=revision, local_dir=directory)
        actual = sha256(directory / "model.safetensors")
        if actual != expected:
            raise SystemExit(f"{repo}@{revision}: model.safetensors sha256 {actual} != pinned {expected}")
        print(f"baked {repo}@{revision} -> {directory}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/opt/progen2/models")
