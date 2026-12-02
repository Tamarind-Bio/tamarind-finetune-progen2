"""Unit tests for the ported pieces: data preparation, the schedule, the prompt shaping and the pad mask."""

from __future__ import annotations

import json
import random
from types import SimpleNamespace

import pytest

import data_prep
import predictor
from data_prep import InputError, training_schedule

# --------------------------------------------------------------------------------------------- data preparation


def test_fasta_records_are_joined_and_empty_records_skipped(tmp_path):
    fasta = tmp_path / "x.fasta"
    fasta.write_text(">a\nMKT\nLLV\n>empty\n>b\nGG\n\n>c\nAAA\n")
    assert data_prep.read_fasta_sequences(fasta) == ["MKTLLV", "GG", "AAA"]


@pytest.mark.parametrize("count, n_train, n_test", [(2, 1, 1), (3, 2, 1), (10, 8, 2), (80, 64, 16), (101, 80, 21)])
def test_split_is_80_20_with_at_least_one_held_out(count, n_train, n_test):
    train, test = data_prep.split_sequences([f"S{i}" for i in range(count)])
    assert (len(train), len(test)) == (n_train, n_test)
    assert sorted(train + test) == sorted(f"S{i}" for i in range(count))


def test_split_is_the_builtin_seed_42_shuffle():
    # get_inputs.progen2_finetune does random.seed(42); random.shuffle(sequences); sequences[:int(n * 0.8)].
    sequences = [f"S{i}" for i in range(20)]
    random.seed(42)
    expected = list(sequences)
    random.shuffle(expected)
    train, test = data_prep.split_sequences(sequences)
    assert train == expected[:16] and test == expected[16:]


@pytest.mark.parametrize("sequences", [[], ["MKT"]])
def test_fewer_than_two_sequences_is_refused(sequences):
    with pytest.raises(InputError):
        data_prep.split_sequences(sequences)


def test_training_lines_carry_family_token_and_both_terminus_markers(tmp_path):
    train_file, test_file = data_prep.write_split(["MKT", "GG"], ["AAA"], tmp_path)
    assert train_file.read_text() == "<|custom|>1MKT2\n<|custom|>1GG2\n"
    assert test_file.read_text() == "<|custom|>1AAA2\n"


# --------------------------------------------------------------------------------------------- schedule
# Expected values are what run-progen2-finetune.sh computes (hand-derived from its arithmetic).


@pytest.mark.parametrize(
    "n_train, epochs, model, batch, accum, warmup, steps",
    [
        (64, 5, "progen2-small", 16, 4, 0, 5),  # 5*64//64 = 5 steps, warmup 5//10 = 0
        (1000, 5, "progen2-small", 16, 4, 7, 78),  # 5000//64 = 78, warmup 7
        (100000, 5, "progen2-small", 16, 4, 200, 7812),  # warmup capped at 200
        (16, 5, "progen2-small", 16, 1, 0, 5),  # < 64: no accumulation, 16 divides 16
        (17, 5, "progen2-small", 1, 1, 8, 85),  # prime: the only dividing batch is 1; warmup 85//10
        (12, 10, "progen2-small", 12, 1, 1, 10),  # largest divisor <= 16 of 12 is 12
        (100, 5, "progen2-medium", 2, 32, 0, 7),  # micro-batch 2, accumulation 4*16/2; steps unchanged (5*100//64)
        (100, 5, "progen2-oas", 2, 32, 0, 7),
        (7, 3, "progen2-medium", 1, 7, 0, 3),  # batch 7 has no divisor 2: micro-batch 1, accumulation 7; 3*7//7 steps
        (1000, 5, "progen2-medium", 2, 32, 7, 78),
    ],
)
def test_schedule_matches_the_builtin_wrapper(n_train, epochs, model, batch, accum, warmup, steps):
    s = training_schedule(n_train, epochs, model)
    assert (s.batch_size, s.accumulation_steps, s.warmup_steps, s.optimizer_steps) == (batch, accum, warmup, steps)


@pytest.mark.parametrize("n_train, epochs", [(0, 5), (10, 0)])
def test_schedule_refuses_nothing_to_train_on(n_train, epochs):
    with pytest.raises(InputError):
        training_schedule(n_train, epochs, "progen2-small")


# --------------------------------------------------------------------------------------------- prompt shaping


def tokenizer_with(tmp_path, added):
    tokens = [{"id": i, "special": True, "content": c} for i, c in enumerate(["<|pad|>", "<|bos|>", "<|eos|>"])]
    tokens += [{"id": 30 + i, "special": False, "content": c} for i, c in enumerate(added)]
    path = tmp_path / "tokenizer.json"
    path.write_text(json.dumps({"added_tokens": tokens}))
    return path


@pytest.mark.parametrize(
    "families, seed, expected",
    [
        (["<|custom|>"], "MIQ", "<|custom|>1MIQ"),  # bare seed: family token + N->C terminus
        (["<|custom|>"], "  MI\nQ ", "<|custom|>1MIQ"),  # whitespace stripped
        (["<|custom|>"], "1MIQ", "<|custom|>1MIQ"),  # terminus already there
        (["<|custom|>"], "2MIQ", "<|custom|>2MIQ"),  # C->N terminus kept
        (["<|custom|>"], "<|custom|>MIQ", "<|custom|>1MIQ"),  # prefix given, terminus added
        (["<|custom|>"], "<|custom|>1MIQ", "<|custom|>1MIQ"),
        (["<|custom|>"], "", "<|custom|>1"),
        (["<|custom|>"], ["MIQ"], "<|custom|>1MIQ"),  # a one-element list
        (["<|a|>", "<|b|>"], "<|b|>1MIQ", "<|b|>1MIQ"),  # several families: the seed must name one
    ],
)
def test_prompt_is_in_the_shape_the_model_was_trained_on(tmp_path, families, seed, expected):
    assert predictor.build_prompt(seed, tokenizer_with(tmp_path, families)) == expected


@pytest.mark.parametrize(
    "families, seed",
    [
        (["<|a|>", "<|b|>"], "MIQ"),  # several families and no prefix
        (["<|custom|>"], "<|other|>MIQ"),  # a family the model was not trained with
        (["<|custom|>"], 5),  # not a string
    ],
)
def test_prompt_refusals(tmp_path, families, seed):
    with pytest.raises((ValueError, TypeError)):
        predictor.build_prompt(seed, tokenizer_with(tmp_path, families))


@pytest.mark.parametrize("n, iters, batch", [(1, 1, 1), (8, 1, 8), (9, 2, 5), (16, 2, 8), (17, 3, 6), (1000, 125, 8)])
def test_sampling_batches_like_the_wrapper(n, iters, batch):
    # run-progen2-inference.sh: iters = ceil(n/8); batch = ceil(n/iters); the extras are trimmed afterwards.
    assert predictor.batching(n) == (iters, batch)
    assert iters * batch >= n


@pytest.mark.parametrize("value, ok", [(15, True), (15.0, True), ("15", True), ("15.0", True), (15.5, False), ("x", False)])
def test_whole_numbers_only(value, ok):
    if ok:
        assert predictor._whole_number("kSamples", value) == 15
    else:
        with pytest.raises(ValueError):
            predictor._whole_number("kSamples", value)


# --------------------------------------------------------------------------------------------- pad mask


def test_pad_mask_leaves_only_the_trailing_pads_out_of_the_loss():
    import torch

    import pad_mask

    labels = torch.tensor(
        [
            [30, 3, 5, 6, 4, 0, 0, 0],  # <|custom|> 1 A B 2 pad pad pad
            [0, 3, 5, 4, 0, 0, 0, 0],  # a family token that is itself id 0: only the SUFFIX is masked
        ]
    )
    masked = pad_mask.mask_padding_labels(labels)
    assert masked.tolist() == [
        [30, 3, 5, 6, 4, -100, -100, -100],
        [0, 3, 5, 4, -100, -100, -100, -100],
    ]
    assert labels[0, -1].item() == 0  # the input is not modified


# --------------------------------------------------------------------------------------------- degenerate samples


def predictor_with_samples(tmp_path, monkeypatch, decoded):
    """A Progen2Predictor whose sampler returns `decoded` for every batch (the model itself is not needed)."""
    import sample

    monkeypatch.setattr(sample, "sample", lambda **kw: list(decoded)[: kw["num_return_sequences"]])
    instance = predictor.Progen2Predictor()
    instance.tokenizer_path = tokenizer_with(tmp_path, ["<|custom|>"])
    instance.model_label = "the model"
    instance.model = SimpleNamespace(config=SimpleNamespace(vocab_size_lm_head=32))
    instance.device = "cpu"
    instance.tokenizer = None  # only the (stubbed) sampler would use it
    return instance


def test_a_degenerate_sample_is_dropped_not_fatal(tmp_path, monkeypatch):
    # "<|custom|>" alone and "<|custom|>1AB<|custom|>" (a second family token swallows the greedy `<|.*|>` strip) are
    # empty after upstream's truncate(); the others are real
    instance = predictor_with_samples(tmp_path, monkeypatch, ["<|custom|>1MKT2", "<|custom|>", "<|custom|>1AB<|custom|>", "<|custom|>1GG1"])
    rows = instance.predict({"seedSequence": "M", "numSequences": 4, "maxLength": 20})
    assert [(r["design_id"], r["sequence"], r["length"]) for r in rows] == [("seq_0", "MKT", 3), ("seq_3", "GG", 2)]


def test_all_samples_empty_fails_with_a_message(tmp_path, monkeypatch):
    instance = predictor_with_samples(tmp_path, monkeypatch, ["<|custom|>", "<|custom|>"])
    with pytest.raises(RuntimeError, match="all 2 sampled sequences were empty"):
        instance.predict({"seedSequence": "M", "numSequences": 2, "maxLength": 20})
