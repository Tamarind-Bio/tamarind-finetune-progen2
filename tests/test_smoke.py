"""CPU smoke: the REAL training path (train.py -> vendored finetune.py), then the REAL predictor entry (python train.py
under TAMARIND_MODE=predict), then the conformance checker.

What is stubbed: only the base model. A 2-layer, 32-wide randomly initialised ProGen stands in for progen2-small (see
conftest.py); the vocabulary, the vendored modeling code, the data split, the schedule, the pad-masked loss, the tracker
and the SDK calls are the real ones.
"""

from __future__ import annotations

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
EPOCHS = 2


@pytest.fixture(scope="module")
def trained(models_dir, example_fasta, tmp_path_factory):
    """Run the training once; the tests below read what it wrote."""
    run_dir = tmp_path_factory.mktemp("run")
    env = {
        **os.environ,
        "TAMARIND_RUN_DIR": str(run_dir),
        "TAMARIND_HYPERPARAMETERS": "",  # declared defaults, overridden by the environment below
        "PROGEN2_MODELS_DIR": str(models_dir),
        "PROGEN2_WORK_DIR": str(run_dir / "work"),
        "pretrainedModel": "hugohrban/progen2-small",
        "fastaFile": str(example_fasta),
        "epochs": str(EPOCHS),
        "CUDA_VISIBLE_DEVICES": "",
    }
    done = subprocess.run([sys.executable, "train.py"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=900, check=False)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    return run_dir, done


def records(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def test_training_run_reports_what_the_platform_reads(trained):
    run_dir, _ = trained
    # Checkpoint names a model directory: weights, tokenizer, config and the sidecar the predictor needs.
    out = subprocess.run(
        [
            sys.executable, "dev/check_conformance.py", str(run_dir),
            "--objective", "val/loss:min",
            "--require-file", "config.json", "--require-file", "model.safetensors",
            "--require-file", "tokenizer.json", "--require-file", "tamarind_sidecar.json",
            "--source", "train.py", "predictor.py",
        ],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert out.returncode == 0, out.stdout + out.stderr


def test_curves_are_on_one_step_axis_and_the_train_loss_is_rescaled(trained):
    run_dir, _ = trained
    metrics = records(run_dir / "metrics.jsonl")
    stepped = [m for m in metrics if m.get("step") is not None]
    by_step: dict[int, dict] = {}
    for m in stepped:
        by_step.setdefault(m["step"], {}).update(m)
    # 64 train sequences, 16 x 4: one optimizer step per epoch. Epoch ends land on steps 1 and 2.
    epoch_ends = {step: v for step, v in by_step.items() if "val/loss" in v}
    assert sorted(epoch_ends) == [1, 2]
    for v in epoch_ends.values():
        # finetune.py's own "TRAIN epoch N" number is mean/accumulation_steps (4 here). With one optimizer step per
        # epoch the step's loss IS the epoch's mean, so a train/loss that is not 4x the logged one means the rescale
        # is missing.
        assert v["train/loss"] == pytest.approx(v["train/step_loss"], rel=1e-5)
    assert "val/baseline_loss" in by_step[0]
    assert any("train/lr" in v for v in by_step.values())
    # final scores: logged at the best checkpoint's step and as a step-less final/* summary
    summary = [m for m in metrics if m.get("step") is None]
    assert any("final/val/loss" in m for m in summary)


def test_upstream_logs_the_loss_divided_by_accumulation(trained):
    """The reason train/loss is rescaled: finetune.py's TRAIN line is 1/4 of the real per-batch mean here."""
    run_dir, done = trained
    lines = [line for line in (done.stderr + done.stdout).splitlines() if "TRAIN epoch 1: loss:" in line]
    assert len(lines) == 1
    upstream = float(lines[0].rsplit(":", 1)[1])
    first = next(m for m in records(run_dir / "metrics.jsonl") if m.get("step") == 1 and "train/loss" in m)
    assert first["train/loss"] == pytest.approx(upstream * 4, rel=1e-4)


def registered_directory(run_dir: Path) -> Path:
    ckpts = records(run_dir / "checkpoints.jsonl")
    live = [c for c in ckpts if (run_dir / c["path"] if not Path(c["path"]).is_absolute() else Path(c["path"])).is_dir()]
    best = min(live, key=lambda c: c["metrics"]["val/loss"])
    path = Path(best["path"])
    return path if path.is_absolute() else run_dir / path


def predict(trained, tmp_path, models_dir, **inputs):
    run_dir, _ = trained
    weights = registered_directory(run_dir)
    out = tmp_path / "predictions.csv"
    inputs_file = tmp_path / "inputs.json"
    inputs_file.write_text(json.dumps(inputs))
    env = {
        **os.environ,
        "TAMARIND_RUN_DIR": str(tmp_path / "predict_run"),
        "TAMARIND_MODE": "predict",  # what the platform sets: run.sh stays `python train.py`
        "TAMARIND_WEIGHTS_DIR": str(weights),
        "TAMARIND_PREDICTOR": "predictor.py:Progen2Predictor",
        "TAMARIND_INPUTS_FILE": str(inputs_file),
        "TAMARIND_PREDICTIONS_FILE": str(out),
        "CUDA_VISIBLE_DEVICES": "",
    }
    done = subprocess.run([sys.executable, "train.py"], cwd=ROOT, env=env, capture_output=True, text=True, timeout=600, check=False)
    return done, out


def test_predictor_serves_the_registered_directory(trained, tmp_path, models_dir):
    inputs = {"seedSequence": "MQIFVK", "numSequences": 10, "kSamples": 15, "temperature": 1.0, "maxLength": 40}
    done, out = predict(trained, tmp_path, models_dir, **inputs)
    assert done.returncode == 0, done.stdout[-2000:] + done.stderr[-3000:]
    check = subprocess.run(
        [
            sys.executable, "dev/check_conformance.py", str(trained[0]), "--objective", "val/loss:min",
            "--predictions", str(out), "--columns", "design_id,sequence,length",
        ],
        capture_output=True, text=True, cwd=ROOT, check=False,
    )
    assert check.returncode == 0, check.stdout + check.stderr
    rows = list(csv.DictReader(out.open()))
    assert 1 <= len(rows) <= 10
    for row in rows:
        assert row["design_id"].startswith("seq_")
        assert int(row["length"]) == len(row["sequence"]) > 0
    # Fixed sampler seed (the built-in wrapper never passes --seed, so upstream's default 42 applies): same inputs,
    # same samples.
    again, out2 = predict(trained, tmp_path, models_dir, **inputs)
    assert again.returncode == 0
    assert out2.read_text() == out.read_text()


@pytest.mark.parametrize(
    "inputs, message",
    [
        ({"seedSequence": "MQ", "temperature": 0}, "temperature must be greater than 0"),
        ({"seedSequence": "MQ", "numSequences": 1001}, "numSequences must be between 1 and 1000"),
        ({"seedSequence": "MQ", "kSamples": 15.5}, "kSamples must be a whole number"),
        ({"seedSequence": "<|other|>MQ"}, "trained with <|custom|>"),
        # the models have a 1024-token context: the sampler would run 1025 tokens and then die on a tensor-shape error
        ({"seedSequence": "MQ", "maxLength": 2000}, "maxLength 2000 is beyond this model's context window of 1024"),
        ({"seedSequence": "MQ", "maxLength": 1026}, "maxLength 1026 is beyond this model's context window of 1024"),
    ],
)
def test_predictor_fails_loudly_where_the_builtin_wrapper_exits_zero(trained, tmp_path, models_dir, inputs, message):
    done, out = predict(trained, tmp_path, models_dir, **{"maxLength": 20, **inputs})
    assert done.returncode != 0
    assert message in done.stderr
    assert not out.exists()
