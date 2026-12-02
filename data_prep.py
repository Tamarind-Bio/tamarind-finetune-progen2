"""Training-data preparation and the optimizer schedule for progen2-finetune.

Ported, not redesigned. Sources (tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8):

- get_inputs.py `progen2_finetune` (lines 15778-15848): FASTA -> shuffled 80/20 split -> train_data.txt and
  test_data.txt, one `<|custom|>1{sequence}2` line per sequence.
- tool_scripts/run-progen2-finetune.sh (the ">>> progen2-train-schedule" and ">>> progen2-micro-batch" blocks): the batch
  size, gradient accumulation and warmup the wrapper chose for the size of the training set and the base model.

The shell logic is reproduced as `training_schedule` so the numbers are the same ones the built-in tool trains with.
"""

from __future__ import annotations

import os
import random
from dataclasses import dataclass
from pathlib import Path

# get_inputs.progen2_finetune: `familyToken` is read from the job row, but the form has no such field, so it is always
# "custom".
FAMILY_TOKEN = "<|custom|>"
# get_inputs.progen2_finetune: random.seed(42); random.shuffle(sequences); split at int(len * 0.8).
SPLIT_SEED = 42
TRAIN_FRACTION = 0.8


class InputError(ValueError):
    """The user's FASTA or settings cannot be trained on. The message is shown to them."""


def read_fasta_sequences(path: str | os.PathLike[str]) -> list[str]:
    """Sequences in file order, multi-line records joined (get_inputs.py:15811-15823).

    Like the built-in tool this does not validate residues; a record with no sequence lines is skipped.
    """
    sequences: list[str] = []
    current = ""
    with open(path) as handle:
        for line in handle:
            line = line.strip()
            if line.startswith(">"):
                if current:
                    sequences.append(current)
                    current = ""
            else:
                current += line
        if current:
            sequences.append(current)
    return sequences


def split_sequences(sequences: list[str]) -> tuple[list[str], list[str]]:
    """The built-in 80/20 split: shuffle with seed 42, first 80% train, the rest held out (get_inputs.py:15824-15833).

    `random.Random(42).shuffle` yields the same permutation as `random.seed(42); random.shuffle`.
    """
    if not sequences:
        raise InputError("No sequences found in the uploaded FASTA file.")
    # One sequence splits into an empty train set (int(1 * 0.8) == 0) and the lone record is moved to test, so there
    # is nothing to train on.
    if len(sequences) < 2:
        raise InputError(
            "ProGen2 finetuning needs at least 2 sequences (one is held out for evaluation); "
            f"your FASTA has {len(sequences)}."
        )
    shuffled = list(sequences)
    random.Random(SPLIT_SEED).shuffle(shuffled)
    split_idx = int(len(shuffled) * TRAIN_FRACTION)
    train, test = shuffled[:split_idx], shuffled[split_idx:]
    # Ensure we have at least one sequence in test set
    if not test and train:
        test = [train.pop()]
    return train, test


def as_training_line(sequence: str) -> str:
    """`<|custom|>1{sequence}2`: family token, N->C terminus marker, residues, C-terminus marker."""
    return f"{FAMILY_TOKEN}1{sequence}2"


def write_split(train: list[str], test: list[str], directory: str | os.PathLike[str]) -> tuple[Path, Path]:
    """Write train_data.txt and test_data.txt (get_inputs.py:15834-15846) and return their paths."""
    out = Path(directory)
    out.mkdir(parents=True, exist_ok=True)
    train_file, test_file = out / "train_data.txt", out / "test_data.txt"
    train_file.write_text("".join(as_training_line(s) + "\n" for s in train))
    test_file.write_text("".join(as_training_line(s) + "\n" for s in test))
    return train_file, test_file


@dataclass(frozen=True)
class Schedule:
    batch_size: int  # per forward pass (the micro-batch)
    accumulation_steps: int  # forward passes per optimizer step
    warmup_steps: int
    optimizer_steps: int  # finetune.py's own count: epochs * N // (batch_size * accumulation_steps)


def training_schedule(n_train: int, epochs: int, model_name: str) -> Schedule:
    """What run-progen2-finetune.sh passes to finetune.py, as arithmetic.

    `model_name` is the base name of the model (`progen2-small`, `progen2-medium`, `progen2-oas`).

    Sizing (">>> progen2-train-schedule"): a set of 64 or more sequences keeps upstream's 16 x 4. A smaller set uses no
    accumulation and the largest batch size <= 16 that divides it, so finetune.py's cosine schedule (sized
    epochs*N//(batch*accumulation)) counts the same steps as its DataLoader runs. Warmup is 10% of the run, capped at
    200.

    Micro-batching (">>> progen2-micro-batch"): progen2-medium and progen2-oas split each batch into micro-batches of at
    most 2 that divide it; the optimizer step (batch_size * accumulation_steps) is unchanged.
    """
    if epochs < 1:
        raise InputError("progen2-finetune: epochs must be at least 1")
    if n_train < 1:
        raise InputError("progen2-finetune: train_data.txt has no training sequences")
    if n_train >= 64:
        batch_size = 16
        accumulation_steps = 4
    else:
        accumulation_steps = 1
        batch_size = 16
        while n_train % batch_size != 0:
            batch_size -= 1
    train_steps = epochs * n_train // (batch_size * accumulation_steps)
    warmup_steps = min(train_steps // 10, 200)

    max_micro_batch = 2 if model_name in ("progen2-medium", "progen2-oas") else batch_size
    micro_batch = max_micro_batch
    while batch_size % micro_batch != 0:
        micro_batch -= 1
    accumulation_steps = accumulation_steps * batch_size // micro_batch
    batch_size = micro_batch
    return Schedule(batch_size, accumulation_steps, warmup_steps, train_steps)
