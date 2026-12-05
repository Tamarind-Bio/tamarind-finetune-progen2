"""ProGen2 finetuning on Tamarind: the built-in `progen2-finetune` tool as a custom tool with live tracking.

Trains the vendored upstream finetune.py (hugohrban/ProGen2-finetuning @ 3532e08d, vendor/progen2_finetuning/) with the
same data preparation, split, batch/accumulation/warmup schedule, learning rate, decay, seed and pad-masked loss as the
built-in tool (data_prep.py, pad_mask.py). What this file adds is reporting: hyperparameters, live curves, a best-by-
validation-loss checkpoint, datasets, and the serving class in predictor.py.

Run locally on CPU with a stand-in base model: see dev/smoke_test.py.
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import tempfile
from pathlib import Path

import tamarind as tm

import tm_track

ROOT = Path(__file__).resolve().parent
VENDOR = ROOT / "vendor" / "progen2_finetuning"
if str(VENDOR) not in sys.path:
    sys.path.insert(0, str(VENDOR))

import data_prep
import pad_mask

# The three finetunable bases (web job_settings.js `progen2-finetune.baseModel` minus progen2-large/-xlarge, which the
# built-in tool refuses: the model and its optimizer state do not fit on the largest GPU).
BASE_MODELS = (
    "hugohrban/progen2-small",
    "hugohrban/progen2-medium",
    "hugohrban/progen2-oas",
)
DEFAULT_BASE_MODEL = "hugohrban/progen2-small"
# Baked into the image at build time by bake_weights.py (outside /app, which the uploaded source replaces).
MODELS_DIR_ENV = "PROGEN2_MODELS_DIR"
DEFAULT_MODELS_DIR = "/opt/progen2/models"

# The wrapper's fixed finetune.py arguments (run-progen2-finetune.sh) and upstream's defaults it does not override.
LEARNING_RATE = 1e-4
DECAY = "cosine"
SEED = 69  # upstream argparse default

OBJECTIVE_METRIC = "val/loss"


@tm.training_run(
    gpu="L40S",
    memory="24Gi",
    cpu=3,
    timeout_hours=24,
    hyperparameters={
        "epochs": tm.Int(5, 1, description="Number of epochs to train the model for"),
    },
    objective=("val/loss", "min"),
    artifact="model",
    plots=[
        {"type": "curve", "metric": "val/loss"},
        {"type": "curve", "metric": "train/loss"},
        {"type": "curve", "metric": "train/step_loss"},
        {"type": "distribution", "metric": "val/loss"},
        {"type": "scatter", "metric": "val/loss", "x": "epochs"},
    ],
)
def main() -> None:
    hp = tm.hyperparameters()
    epochs = int(hp["epochs"])
    base_model = (os.environ.get("pretrainedModel") or DEFAULT_BASE_MODEL).strip()
    if base_model not in BASE_MODELS:
        raise data_prep.InputError(
            f"Finetuning {base_model} is not supported. Choose one of: {', '.join(BASE_MODELS)}."
        )
    tm.base_model(base_model)  # the Hub repo id of the chosen variant, as bake_weights.py spells it
    model_name = base_model.rsplit("/", 1)[-1]
    model_dir = Path(os.environ.get(MODELS_DIR_ENV) or DEFAULT_MODELS_DIR) / model_name
    if not (model_dir / "config.json").is_file():
        raise FileNotFoundError(f"base model {base_model} is not baked into this image at {model_dir}")

    fasta = os.environ.get("fastaFile")
    if not fasta or not Path(fasta).is_file():
        raise FileNotFoundError(f"training FASTA not found (fastaFile={fasta!r})")

    train_seqs, test_seqs = data_prep.split_sequences(data_prep.read_fasta_sequences(fasta))
    work = Path(os.environ.get("PROGEN2_WORK_DIR") or tempfile.mkdtemp(prefix="progen2-"))
    train_file, test_file = data_prep.write_split(train_seqs, test_seqs, work)
    print(f"Created {train_file} with {len(train_seqs)} sequences")
    print(f"Created {test_file} with {len(test_seqs)} sequences")

    schedule = data_prep.training_schedule(len(train_seqs), epochs, model_name)
    print(
        f"progen2-finetune: {len(train_seqs)} train sequences -> batch_size={schedule.batch_size} "
        f"accumulation_steps={schedule.accumulation_steps} optimizer_steps={schedule.optimizer_steps} "
        f"warmup_steps={schedule.warmup_steps}"
    )

    # The split the model is scored on: 80/20, seed 42, fixed by the built-in tool. It is the only held-out data there is
    # (no separate test set), so the checkpoint is chosen and reported on the same sequences.
    tm_track.log_dataset_safe(train_seqs, "train", name="train 80%")
    tm_track.log_dataset_safe(test_seqs, "validation", name="validation 20%")

    # Imported after VENDOR is on sys.path.
    import finetune
    from models.progen.modeling_progen import ProGenForCausalLM

    # The built-in launcher masks pad positions out of the loss before running finetune.py (see pad_mask.py).
    pad_mask.install_pad_masked_loss(ProGenForCausalLM)

    args = argparse.Namespace(
        model=str(model_dir),
        device="cuda",  # finetune.py falls back to CPU, with a warning, when CUDA is missing
        train_file=str(train_file),
        test_file=str(test_file),
        seed=SEED,
        batch_size=schedule.batch_size,
        accumulation_steps=schedule.accumulation_steps,
        epochs=epochs,
        lr=LEARNING_RATE,
        warmup_steps=schedule.warmup_steps,
        # Only read by upstream's own save branch, which the tracker replaces: the tracker saves every improving epoch.
        checkpoint_rate=1,
        decay=DECAY,
        save_optimizer=False,
        eval_before_train=True,
        debug=False,
    )
    tracker = Tracker(
        total_steps=schedule.optimizer_steps,
        sidecar={
            "tool": "progen2-finetune",
            "baseModel": base_model,
            "familyToken": data_prep.FAMILY_TOKEN,
            "epochsRequested": epochs,
            "seed": SEED,
            "learningRate": LEARNING_RATE,
            "decay": DECAY,
            "batchSize": schedule.batch_size,
            "accumulationSteps": schedule.accumulation_steps,
            "warmupSteps": schedule.warmup_steps,
            "trainSequences": len(train_seqs),
            "validationSequences": len(test_seqs),
        },
    )
    finetune.main(args, tracker)
    tracker.finish()


class Tracker:
    """The `tracker` hook the vendored finetune.py calls: logs curves and saves the best epoch as a checkpoint.

    One step axis: the optimizer step. Per-step values land on their own step; the epoch-end values (train/loss,
    val/loss and the checkpoint) land on the step the epoch ended at, so a checkpoint's metrics are the ones logged at its
    step. Step logging is thinned by Stride to stay far under the UI's 20,000-point series cap.
    """

    def __init__(self, *, total_steps: int, sidecar: dict) -> None:
        self.step = 0  # optimizer steps taken
        self._last_eval_step = 0
        self.stride = tm_track.Stride(total_steps=total_steps, max_points=2000)
        self.best = tm_track.Best(OBJECTIVE_METRIC, mode="min")
        self.sidecar = dict(sidecar)
        self.train_loss: float | None = None
        self.eval_step = 0
        self.saved = False
        self._epoch_metrics: dict[str, float] = {}

    # -- called from vendor/progen2_finetuning/finetune.py ----------------------------------------------------------
    def on_baseline_eval(self, loss: float) -> None:
        """The base model's held-out loss before any update (upstream computes and discards it)."""
        tm_track.log({"val/baseline_loss": loss}, step=0)

    def on_step(self, epoch: int, epoch_fraction: float, loss: float, lr: float) -> None:
        """One optimizer step. `loss` is that step's mean loss over its accumulated micro-batches (true scale)."""
        self.step += 1
        if self.stride(self.step):
            tm_track.log(
                {"train/step_loss": loss, "train/lr": lr, "epoch": (epoch - 1) + epoch_fraction},
                step=self.step,
            )

    def on_train_epoch_end(self, epoch: int, loss: float) -> None:
        """Mean training loss over the epoch's micro-batches, on the true scale. finetune.py's own "TRAIN epoch N" line
        divides each loss by accumulation_steps before summing and so reports mean/accumulation_steps (4 for most runs, 32
        for medium/oas); the vendored hook multiplies it back, so this is comparable with val/loss and train/step_loss."""
        self.train_loss = loss

    def count_scored_targets(self, batch) -> int:
        """Called by the vendored evaluate for every held-out batch: the targets its mean loss is taken over, so the epoch's
        val/loss is the mean over all of them. Without it the value depends on how the shuffled held-out set happens to be
        cut into batches (a short last batch counts as much as a full one), and the best epoch is picked on that noise."""
        return pad_mask.count_scored_targets(batch)

    def on_eval_end(self, epoch: int, loss: float) -> None:
        self.eval_step = max(self.step, self._last_eval_step)
        self._last_eval_step = self.eval_step
        metrics = {OBJECTIVE_METRIC: loss}
        if self.train_loss is not None:
            metrics["train/loss"] = self.train_loss
        metrics["epoch"] = float(epoch)
        tm_track.log(metrics, step=self.eval_step)
        self._epoch_metrics = {k: v for k, v in metrics.items() if k != "epoch"}

    def save_epoch(self, epoch: int, model, tokenizer, optimizer, scheduler) -> None:
        """Save this epoch as a complete, loadable model directory when it is the best so far (always for the first).

        The directory is what the predictor loads: config.json + model.safetensors + tokenizer.json (+ the sidecar)."""
        metrics = self._epoch_metrics
        improved = self.best.update(metrics, self.eval_step)
        if not (improved or not self.saved):
            return

        def save_fn(path: Path) -> None:
            model.save_pretrained(path)
            tokenizer.save(os.path.join(path, "tokenizer.json"), pretty=True)

        tm_track.save_checkpoint(
            self.eval_step,
            metrics,
            save_fn,
            sidecar={**self.sidecar, "epoch": epoch, "valLoss": metrics[OBJECTIVE_METRIC]},
        )
        self.saved = True

    def finish(self) -> None:
        if not self.saved:
            raise RuntimeError("training finished without saving a checkpoint; no model to register")
        value = self.best.value
        if value is not None and math.isfinite(value):
            tm_track.log_final({OBJECTIVE_METRIC: value}, self.best.step)


if __name__ == "__main__":
    main()
