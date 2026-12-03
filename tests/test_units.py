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


# --------------------------------------------------------------------------------------------- held-out loss


class TokenIdLoss:
    """A stand-in model whose loss at each scored target is that target's token id, so a batch's loss is the mean id over
    the targets the pad-masked labels leave in: the shape of ProGen's mean cross entropy over its shifted labels, with
    per-batch means that differ with the batch's composition (as real ones do)."""

    def __init__(self):
        import torch

        self.device = torch.device("cpu")

    def eval(self):
        return self

    def __call__(self, batch, labels):
        import pad_mask

        targets = pad_mask.mask_padding_labels(labels)[..., 1:]
        return SimpleNamespace(loss=targets[targets != pad_mask.IGNORE_INDEX].float().mean())


@pytest.mark.parametrize("before_train", [False, True], ids=["epoch-eval", "baseline-eval"])
@pytest.mark.parametrize(
    "n_rows, eval_batch",
    [(20, 8), (65, 64), (7, 4), (5, 16)],  # last batch 4 of 8, 1 of 64, 3 of 4, and one single batch
)
def test_held_out_loss_is_the_mean_over_scored_targets_whatever_the_batching(n_rows, eval_batch, before_train):
    """finetune.py's evaluate averages per-batch mean losses, so a short last batch (and the held-out loader shuffles, so a
    different subset each epoch) counts as much as a full one. val/loss picks the best epoch, so with a tracker it must be
    the mean over every scored target of the set, the same on every shuffle."""
    import finetune
    import torch

    import train

    rng = random.Random(3)
    rows = []
    for _ in range(n_rows):
        length = rng.randint(3, 11)  # real tokens, then pads to a fixed 12; longer rows score higher, so batches differ
        rows.append(torch.tensor([length * 10 + rng.randint(0, 5) for _ in range(length)] + [0] * (12 - length)))
    targets = [t for row in rows for t in row[1 : int((row != 0).sum())].tolist()]  # what the pad-masked loss scores
    true_mean = sum(targets) / len(targets)

    class Rows(torch.utils.data.Dataset):
        def __len__(self):
            return len(rows)

        def __getitem__(self, i):
            return rows[i]

    tracker = train.Tracker(total_steps=1, sidecar={})
    args = SimpleNamespace(batch_size=max(eval_batch // 4, 1))
    seen = []
    for seed in range(4):
        torch.manual_seed(seed)  # a different shuffle of the held-out set each time
        seen.append(finetune.evaluate(TokenIdLoss(), Rows(), args, before_train=before_train, tracker=tracker))
    assert seen == pytest.approx([true_mean] * 4, rel=1e-5), f"held-out loss moves with the batching: {seen} vs {true_mean}"

    # No tracker: upstream's own number. It is the set's mean only when one batch holds the whole set, so the fixture does
    # tell the two apart (the check above is not satisfied by the unweighted mean).
    torch.manual_seed(0)
    upstream = finetune.evaluate(TokenIdLoss(), Rows(), args, before_train=before_train)
    if not before_train and n_rows <= eval_batch:
        assert upstream == pytest.approx(true_mean, rel=1e-5)
    else:
        assert upstream != pytest.approx(true_mean, rel=1e-3)


# --------------------------------------------------------------------------------------------- degenerate samples


def real_tokenizer():
    import conftest
    from tokenizers import Tokenizer

    return Tokenizer.from_str(json.dumps(conftest.tokenizer_json()))


def predictor_with_samples(tmp_path, monkeypatch, decoded):
    """A Progen2Predictor whose sampler returns `decoded` for every batch (the model itself is not needed)."""
    import sample

    monkeypatch.setattr(sample, "sample", lambda **kw: list(decoded)[: kw["num_return_sequences"]])
    instance = predictor.Progen2Predictor()
    instance.tokenizer_path = tokenizer_with(tmp_path, ["<|custom|>"])
    instance.model_label = "the model"
    instance.model = SimpleNamespace(config=SimpleNamespace(vocab_size_lm_head=32, n_positions=1024))
    instance.device = "cpu"
    instance.tokenizer = real_tokenizer()  # predict() counts the prompt's tokens; the (stubbed) sampler does not use it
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


# --------------------------------------------------------------------------------------------- context window

CONTEXT = 32  # n_positions of the model the guard is measured on; the shipped models have 1024


@pytest.mark.parametrize(
    "residues, max_length, refused",
    [
        (3, 20, False),  # well inside the window
        (3, CONTEXT, False),
        (3, CONTEXT + 1, False),  # the most the model can emit: the last token is predicted from a full window
        (3, CONTEXT + 2, True),  # one more and the last pass sees CONTEXT + 1 tokens
        (3, 3 * CONTEXT, True),  # the finding's shape: maxLength 2000 on a 1024-position model
        (CONTEXT - 1, CONTEXT + 1, False),  # a long prompt that still fits
        (CONTEXT + 8, 20, False),  # a prompt past the window with maxLength below it: no pass runs, the prompt comes back
        (CONTEXT + 8, CONTEXT + 9, False),  # maxLength equal to the prompt's 41 tokens: still no pass
        (CONTEXT + 8, CONTEXT + 10, True),  # one token to generate from a prompt past the window: the first pass fails
    ],
)
def test_the_context_window_guard_agrees_with_the_real_sampler(residues, max_length, refused):
    import torch
    from models.progen.configuration_progen import ProGenConfig
    from models.progen.modeling_progen import ProGenForCausalLM
    from sample import sample

    torch.manual_seed(0)
    model = ProGenForCausalLM(
        ProGenConfig(vocab_size_emb=32, vocab_size_lm_head=32, n_positions=CONTEXT, embed_dim=32, n_layer=2, n_head=2, rotary_dim=8)
    ).eval()
    tokenizer = real_tokenizer()
    prompt = "1" + "M" * residues

    sampler_fails = False
    try:
        sample(model, tokenizer, torch.device("cpu"), prompt, max_length, 2)
    except RuntimeError:  # the tensor-shape error from the causal-mask buffer or the rotary table
        sampler_fails = True
    prompt_tokens = predictor.prompt_length(tokenizer, prompt)
    try:
        predictor.check_context_window(prompt_tokens, max_length, CONTEXT)
        guard_refuses, message = False, ""
    except ValueError as exc:
        guard_refuses, message = True, str(exc)

    assert sampler_fails == refused  # the table states what the sampler really does
    assert guard_refuses == refused  # and the guard refuses exactly those requests, no valid one
    if refused:  # the message names the thing the user can change
        assert ("seed sequence" in message) == (prompt_tokens > CONTEXT)
