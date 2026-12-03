"""Serve a model trained by this tool: the built-in `progen2-inference` tool as a `@tm.predictor`.

Ported from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8:

- tool_scripts/run-progen2-inference.sh: the numSequences batching (at most 8 per batch, spread evenly, first n kept),
  the fixed sampler seed (upstream sample.py's default 42, which the wrapper never overrides) and offline mode.
- get_inputs.py `progen2_inference` helpers (lines 16145-16197): the prompt in the shape the model was trained on
  (`<family token>` + terminus `1` + residues), taken from the model's own tokenizer.json. Without it upstream's
  truncate() reverses every sample whose terminus is not "1".
- process_outputs.py `process_progen2_inference` (lines 27331-27366): the table is derived from the sampled FASTA
  records: `design_id` (`seq_N`), `sequence`, `length`; empty records are dropped.

What differs, on purpose: the built-in wrapper exits 0 when sample.py fails (it only echoes, run-progen2-inference.sh:
90-100) and the job then dies later in an unrelated step. Here any failure raises and fails the job. The checkpoint-safety
checks the built-in runs on a user-writable model folder (size bounds, architecture and shard-name checks) are not
carried over: a predictor loads the registered artifact of its own tool, which this repo wrote. A maxLength beyond the model's
context window (or a seed past it) is refused up front (check_context_window): upstream's sampler would run until the cache
outgrows the model's fixed causal mask and then fail with a tensor-shape error.
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path
from typing import Any

import tamarind as tm

VENDOR = Path(__file__).resolve().parent / "vendor" / "progen2_finetuning"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

# Form defaults of progen2-inference (web job_settings.js).
DEFAULT_K_SAMPLES = 15
DEFAULT_TEMPERATURE = 1.0
DEFAULT_MAX_LENGTH = 512
DEFAULT_NUM_SEQUENCES = 8
MAX_NUM_SEQUENCES = 1000
# sample.py's --seed default; the wrapper never passes --seed.
SAMPLER_SEED = 42
# The wrapper samples at most 8 sequences per batch (the batch holds its KV cache for every sequence at once).
MAX_BATCH = 8


def _setting(inputs: dict[str, Any], name: str, default: Any = None) -> Any:
    """inputs.json first, then the environment variable of the same name (the platform exports every setting)."""
    value = inputs.get(name)
    if value is None or value == "":
        value = os.environ.get(name)
    return default if value is None or value == "" else value


def _whole_number(name: str, value: Any) -> int:
    """An integer from a form `number` (which may arrive as 15, 15.0 or "15"). A fractional value is refused: upstream's
    argparse takes int, so the built-in tool failed on it."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a whole number, got {value!r}") from None
    if number != int(number):
        raise ValueError(f"{name} must be a whole number, got {value!r}")
    return int(number)


def family_tokens(tokenizer_path: str | os.PathLike[str]) -> list[str]:
    """The family tokens a finetune conditioned on: the checkpoint's NON-special `<|...|>` added tokens
    (get_inputs.py `_progen2_family_tokens`)."""
    with open(tokenizer_path) as f:
        added = json.load(f).get("added_tokens") or []
    return [
        tok["content"]
        for tok in added
        if not tok.get("special") and re.fullmatch(r"<\|.*\|>", tok.get("content") or "")
    ]


def build_prompt(seed: Any, tokenizer_path: str | os.PathLike[str], model_label: str = "this model") -> str:
    """The prompt in the shape the model was trained on: <family token>, terminus, residues.

    The finetune trains on `<|custom|>1SEQ2`. A bare seed like `MIQ` is outside that distribution, and upstream
    sample.py's truncate() strips the family token, then takes the next character as the terminus and REVERSES the sample
    unless it is "1". Add the family token when the seed has none, and "1" (N->C) when it does not already start with a
    terminus (get_inputs.py `_progen2_prompt`).
    """
    if isinstance(seed, list) and len(seed) == 1:
        seed = seed[0]
    if seed is None:
        seed = ""
    if not isinstance(seed, str):
        raise TypeError("The seed sequence must be a single sequence.")
    seed = re.sub(r"\s+", "", seed)
    families = family_tokens(tokenizer_path)
    match = re.match(r"<\|.*?\|>", seed)
    prefix, rest = (match.group(0), seed[match.end():]) if match else ("", seed)
    if prefix and families and prefix not in families:
        raise ValueError(
            f"The seed sequence starts with {prefix}, but {model_label} was trained with {', '.join(families)}. "
            "Use that token or drop the prefix."
        )
    if not prefix:
        if len(families) == 1:
            prefix = families[0]
        elif len(families) > 1:
            raise ValueError(
                f"{model_label} was trained on several protein families ({', '.join(families)}). "
                "Start the seed sequence with the one to sample."
            )
    if not rest.startswith(("1", "2")):
        rest = "1" + rest
    return prefix + rest


def batching(num_sequences: int) -> tuple[int, int]:
    """(iters, batch_size) as run-progen2-inference.sh computes them: at most 8 per batch, spread evenly."""
    iters = (num_sequences + MAX_BATCH - 1) // MAX_BATCH
    batch_size = (num_sequences + iters - 1) // iters
    return iters, batch_size


def prompt_length(tokenizer: Any, prompt: str) -> int:
    """How many tokens upstream sample() starts from: it keeps the first `count of non-zero ids` ids of the encoding."""
    return sum(1 for token_id in tokenizer.encode(prompt).ids if token_id != 0)


def check_context_window(prompt_tokens: int, max_length: int, n_positions: int) -> None:
    """Refuse a request the model's context window cannot serve, before any sampling work is done.

    Upstream sample() feeds the prompt, then one token per pass, and appends a sampled token after each pass until the
    sequence holds `max_length` tokens, so its last pass sees `max_length - 1` tokens (the final token is predicted from
    them and never fed back). ProGen2 builds a fixed `n_positions` x `n_positions` causal mask and `n_positions` rotary
    positions, so a pass over more than `n_positions` tokens dies with a tensor-shape error, after all the earlier passes.
    A request that never enters the loop (`max_length` not above the prompt) feeds nothing and returns the prompt, as the
    built-in tool does; it stays valid. Measured against the real sampler in tests/test_units.py.
    """
    if max_length <= prompt_tokens or max_length - 1 <= n_positions:
        return
    if prompt_tokens > n_positions:
        raise ValueError(
            f"The seed sequence is {prompt_tokens} tokens with the family token and the start marker, but this model's "
            f"context window is {n_positions} tokens. Use a shorter seed."
        )
    raise ValueError(
        f"maxLength {max_length} is beyond this model's context window of {n_positions} tokens: it can generate "
        f"{n_positions + 1} tokens at most, counting the family token, the start marker and the seed. "
        f"Use a maxLength of {n_positions + 1} or less."
    )


@tm.predictor(
    gpu="T4",
    memory="12Gi",
    task="generate",
    inputs=[
        {
            "name": "seedSequence",
            "type": "sequence",
            "required": True,
            "displayName": "Seed sequence",
            "descr": "Fixed initial part of the sequence the generation continues from. Residues only is fine: the "
            "model's family token and the N-to-C start marker are added for you.",
        },
        {
            "name": "numSequences",
            "type": "number",
            "default": 8,
            "lowerBound": 1,
            "upperBound": 1000,
            "displayName": "Number of sequences",
            "descr": "How many sequences to generate, from 1 to 1000. Default 8. They are sampled 8 at a time, so "
            "runtime grows with the count.",
        },
        {
            "name": "kSamples",
            "type": "number",
            "default": 15,
            "lowerBound": 0,
            "displayName": "k samples",
            "descr": "Top-k sampling: sample only from the k most likely next residues at each step. 0 turns top-k "
            "sampling off.",
        },
        {
            "name": "temperature",
            "type": "number",
            "default": 1.0,
            "displayName": "temperature",
            "descr": "Sampling temperature. Higher values give more diverse, less likely sequences. Default 1.0",
        },
        {
            "name": "maxLength",
            "type": "number",
            "default": 512,
            "lowerBound": 1,
            "displayName": "Max length",
            "descr": "Maximum length of the generated sequence in tokens, counting the family token, the start marker "
            "and the seed. Default 512",
        },
    ],
    outputs={"design_id": "string", "sequence": "sequence", "length": "number"},
)
class Progen2Predictor:
    def load(self, artifact_dir: str | os.PathLike[str]) -> None:
        import torch
        from models.progen.modeling_progen import ProGenForCausalLM
        from tokenizers import Tokenizer

        # Offline, as the built-in wrapper sets them: everything is in the artifact and the image.
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
        path = Path(artifact_dir)
        for needed in ("config.json", "tokenizer.json"):
            if not (path / needed).is_file():
                raise FileNotFoundError(f"{needed} is missing from the model directory {path}")
        self.tokenizer_path = path / "tokenizer.json"
        self.model_label = f"the model '{path.name}'"
        if torch.cuda.is_available():
            self.device = torch.device("cuda")
        else:
            print("CUDA not available. Falling back to CPU.", file=sys.stderr)
            self.device = torch.device("cpu")
        self.model = ProGenForCausalLM.from_pretrained(str(path)).to(self.device)
        self.tokenizer = Tokenizer.from_file(str(self.tokenizer_path))
        self.tokenizer.no_padding()

    def predict(self, inputs: dict[str, Any]) -> list[dict[str, Any]]:
        import torch
        from sample import sample, truncate

        seed_sequence = _setting(inputs, "seedSequence")
        num_sequences = _whole_number("numSequences", _setting(inputs, "numSequences", DEFAULT_NUM_SEQUENCES))
        if not 1 <= num_sequences <= MAX_NUM_SEQUENCES:
            raise ValueError(f"numSequences must be between 1 and {MAX_NUM_SEQUENCES}, got {num_sequences}")
        top_k = _whole_number("kSamples", _setting(inputs, "kSamples", DEFAULT_K_SAMPLES))
        if top_k < 0:
            raise ValueError(f"kSamples must be 0 or more, got {top_k}")
        max_length = _whole_number("maxLength", _setting(inputs, "maxLength", DEFAULT_MAX_LENGTH))
        if max_length < 1:
            raise ValueError(f"maxLength must be at least 1, got {max_length}")
        try:
            temperature = float(_setting(inputs, "temperature", DEFAULT_TEMPERATURE))
        except (TypeError, ValueError):
            raise ValueError(f"temperature must be a number, got {_setting(inputs, 'temperature')!r}") from None
        if not temperature > 0:  # the sampler divides the logits by it; 0 is a divide-by-zero upstream
            raise ValueError(f"temperature must be greater than 0, got {temperature}")

        prompt = build_prompt(seed_sequence, self.tokenizer_path, self.model_label)
        check_context_window(prompt_length(self.tokenizer, prompt), max_length, self.model.config.n_positions)
        # sample.py: k == 0 or k above the output vocabulary means no top-k.
        if top_k == 0 or top_k > self.model.config.vocab_size_lm_head:
            top_k = None
        iters, batch_size = batching(num_sequences)

        # sample.py main(): seeds once, then runs the batches one after another on that stream.
        os.environ["PYTHONHASHSEED"] = str(SAMPLER_SEED)
        os.environ["TOKENIZERS_PARALLELISM"] = "false"
        torch.manual_seed(SAMPLER_SEED)
        torch.cuda.manual_seed(SAMPLER_SEED)

        records: list[tuple[str, str]] = []
        for i in range(iters):
            samples = sample(
                model=self.model,
                tokenizer=self.tokenizer,
                device=self.device,
                prompt=prompt,
                num_return_sequences=batch_size,
                temperature=temperature,
                max_length=max_length,
                top_k=top_k,
            )
            for j, decoded in enumerate(samples):
                try:
                    sequence = truncate(decoded)
                except IndexError:
                    # Upstream truncate() reads seq[0]: a sample with nothing left after the family token (a degenerate draw,
                    # or one that ends in a second family token) crashed the whole sampler. It is an empty record here,
                    # dropped below like the built-in processor drops empty ones; if every sample is empty the job fails.
                    sequence = ""
                records.append((f"seq_{i * batch_size + j}", sequence))
        # The wrapper keeps exactly the first numSequences records; the processor then drops empty ones.
        records = records[:num_sequences]
        rows = [{"design_id": name, "sequence": seq, "length": len(seq)} for name, seq in records if seq]
        if not rows:
            raise RuntimeError(
                f"all {len(records)} sampled sequences were empty (the model produced a terminus first); "
                "try a longer seed, a higher temperature or a larger maxLength"
            )
        return rows
