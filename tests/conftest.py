"""Shared fixtures, all generated in code (no data file is committed): a tiny randomly initialised ProGen2 stand-in for the
three baked base models, the ProGen2 tokenizer, and an example FASTA.

The built-in tool finetunes hugohrban/progen2-small|medium|oas (150M to 760M parameters). A CPU smoke cannot download
those (multi-GB for medium/oas, 600 MB for small), so tests run the REAL train.py / finetune.py / predictor.py code on
a 2-layer, 32-wide ProGen with the REAL ProGen2 vocabulary. The stand-in is saved as models/progen2-small so the same
lookup train.py does in the image works.
"""

from __future__ import annotations

import json
import random
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
VENDOR = ROOT / "vendor" / "progen2_finetuning"
for path in (str(ROOT), str(VENDOR)):
    if path not in sys.path:
        sys.path.insert(0, path)

# The ProGen2 vocabulary (identical in tokenizer.json of progen2-small, -medium and -oas on the Hub, checked 2026-12-01):
# three special tokens, the two terminus markers "1" and "2", then the 25 letters used by the models.
SPECIAL = ("<|pad|>", "<|bos|>", "<|eos|>")
VOCAB = {tok: i for i, tok in enumerate([*SPECIAL, "1", "2", *"ABCDEFGHIKLMNOPQRSTUVWXYZ"])}

UBIQUITIN = "MQIFVKTLTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKESTLHLVLRLRGG"  # UniProt P0CG48
AMINO = "ACDEFGHIKLMNPQRSTVWY"


def tokenizer_json() -> dict:
    byte_level = {"add_prefix_space": False, "trim_offsets": True}
    return {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {"id": VOCAB[t], "special": True, "content": t, "single_word": False, "lstrip": False, "rstrip": False,
             "normalized": False}
            for t in SPECIAL
        ],
        "normalizer": None,
        "pre_tokenizer": {"type": "ByteLevel", **byte_level},
        "post_processor": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True},
        "decoder": {"type": "ByteLevel", "add_prefix_space": True, "trim_offsets": True},
        "model": {
            "type": "BPE", "dropout": None, "unk_token": None, "continuing_subword_prefix": None,
            "end_of_word_suffix": None, "fuse_unk": False, "vocab": VOCAB, "merges": [],
        },
    }


def write_example_fasta(path: Path, count: int = 80) -> Path:
    """`count` point-mutant variants of human ubiquitin, seed 7. 80 sequences split 64 train / 16 held out, so the
    16 x 4 batch/accumulation path runs. Synthetic: a stand-in for "a protein family", not meant to give a useful model."""
    rng = random.Random(7)
    records = []
    for i in range(count):
        seq = list(UBIQUITIN)
        for pos in rng.sample(range(len(seq)), rng.randint(1, 6)):
            seq[pos] = rng.choice(AMINO)
        records.append(f">variant_{i:02d}\n{''.join(seq)}\n")
    path.write_text("".join(records))
    return path


def build_tiny_base_model(directory: Path) -> Path:
    import torch
    from models.progen.configuration_progen import ProGenConfig
    from models.progen.modeling_progen import ProGenForCausalLM

    torch.manual_seed(0)
    # n_positions must stay 1024: finetune.py pads every sequence to 1024 tokens. 30 tokens plus 2 spare embedding rows,
    # as in the real models (vocab_size_emb 32).
    config = ProGenConfig(
        vocab_size_emb=32, vocab_size_lm_head=32, n_positions=1024, embed_dim=32, n_layer=2, n_head=2, rotary_dim=8
    )
    model = ProGenForCausalLM(config)
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(directory)
    (directory / "tokenizer.json").write_text(json.dumps(tokenizer_json()))
    return directory


@pytest.fixture(scope="session")
def models_dir(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("progen2-models")
    build_tiny_base_model(root / "progen2-small")
    return root


@pytest.fixture(scope="session")
def example_fasta(tmp_path_factory) -> Path:
    return write_example_fasta(tmp_path_factory.mktemp("data") / "example.fasta")
