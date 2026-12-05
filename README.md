# ProGen2 Finetuning

Finetune the generative protein language model [ProGen2](https://github.com/salesforce/progen) on your own protein family
on Tamarind, watch the training and held-out loss live, compare runs in Experiments, and generate new sequences from the
trained model. Open source; fork it to change the training.

This is the Tamarind built-in `progen2-finetune` tool (and the model-serving half of `progen2-inference`) as a custom
tool, with live tracking added. The training algorithm is the built-in tool's; see "Differences from the built-in
Tamarind tool" for what changed.

## What it trains

Upload a FASTA file of related protein sequences (at least 2; a few hundred or more is typical). 80% of the sequences,
chosen by a fixed shuffle (seed 42), train the model and 20% are held out and scored after every epoch. Each training
line is `<|custom|>1{sequence}2`: a family token, an N-to-C start marker, the residues and an end marker. The model is
then a generator for that family.

**Input format** (`fastaFile`): standard FASTA, any record may span several lines.

```
>variant_00
MQIFVKELTGKTITLEVEPDDTIENVKAKIQDKEGIPPDQQRLIFAGKQLVDGRTLSDYNIQKESTLHLVLRLRGG
>variant_01
MQIFVKTCTGKTITLEVEPSDTIENVKAKIQDKEGIPPDQQRLIFAGKQLEDGRTLSDYNIQKEDTLHLVLRLRHG
```

Residues are not validated, as in the built-in tool: use the 20 standard amino-acid letters.

## Settings

| Setting | Type | Default | Meaning |
|---|---|---|---|
| `pretrainedModel` | input (dropdown) | `hugohrban/progen2-small` | Base model: `progen2-small` (151M parameters), `progen2-medium` or `progen2-oas` (764M). `progen2-large` and `-xlarge` are not offered: the model and its optimizer state do not fit on the largest GPU available. |
| `fastaFile` | input (file, `.fasta`) | required | The training sequences. |
| `epochs` | hyperparameter (int, min 1) | 5 | Number of passes over the training split. No upper bound, as in the built-in tool; the run is stopped at the 24 h limit. |

Everything else is fixed, as in the built-in tool: Adam, learning rate 1e-4 with cosine decay, seed 69, a batch size and
gradient accumulation chosen from the size of the training set (16 x 4 from 64 sequences up; smaller sets use no
accumulation and the largest batch size up to 16 that divides the set), warmup of 10% of the steps capped at 200, and
micro-batches of 2 for `progen2-medium` and `progen2-oas`. Padding is left out of the loss (see `pad_mask.py`).

## What it reports

Live, on one step axis (the optimizer step):

| Series | Meaning |
|---|---|
| `train/step_loss` | Mean loss of each optimizer step (thinned to at most 2,000 points). |
| `train/lr` | Learning rate after the step. |
| `train/loss` | Mean training loss of the epoch, **on the true per-batch scale** (see below). |
| `val/loss` | Mean loss over every scored token of the 20% held-out split, after each epoch (not upstream's mean of per-batch means: see Differences). **The objective (min).** |
| `val/baseline_loss` | The base model's held-out loss before any update (step 0). Upstream computes and discards it. |
| `epoch` | Epoch number (fractional on the per-step series). |

`train/loss` is not the number upstream prints. Upstream divides each batch loss by the number of accumulation steps
before summing, so its "TRAIN epoch N: loss" line is the real mean divided by 4 (32 for `progen2-medium` and `-oas`) while
its "EVAL loss" is undivided. Here `train/loss` is multiplied back, so it is on the same scale as `val/loss` and
`train/step_loss`.

Checkpoints: every epoch that improves `val/loss` is saved as a complete model directory, and the best one is
registered as the model. Final: `val/loss` of the best epoch, logged at its step. Datasets: the train and validation
splits are recorded with `tm.log_dataset`.

**No separate test set.** The 20% split is the only held-out data, so the epoch is chosen and reported on the same
sequences (the best-of-N number is slightly optimistic). The split is fixed by the code (seed 42), so changing the
number of epochs does not change which sequences are held out and runs stay comparable.

## Serving the model

`@tm.predictor` (`predictor.py`): given a seed sequence, samples new sequences from the model trained here. Models
trained by this tool only; `progen2-inference` needs a finetuned model and there is no base-model mode to lose.

| Input | Default | Meaning |
|---|---|---|
| `seedSequence` | required | Fixed start of the sequence. Residues alone are fine: the model's family token and the N-to-C marker are added from the model's own `tokenizer.json` (without them a bare seed comes back reversed). |
| `numSequences` | 8 | 1 to 1000. Sampled at most 8 at a time, spread evenly; extras are dropped. |
| `kSamples` | 15 | Top-k sampling; 0 turns it off. |
| `temperature` | 1.0 | Must be above 0. |
| `maxLength` | 512 | Maximum length in tokens, counting the family token, the start marker and the seed. |

Output (`predictions.csv`): `design_id` (`seq_N`), `sequence`, `length`; sequences that came back empty are dropped, as
in the built-in tool. The sampler seed is fixed at 42, so the same inputs return the same sequences.

## Differences from the built-in Tamarind tool

Only what the platform forces or tracking needs:

- **The base-model input is called `pretrainedModel`**, not `baseModel`. The platform reserves `baseModel` (and `model`,
  `modelId`, `trainingJob`, `task`) for a tool that has a predictor.
- **The best epoch ships, not the last.** The built-in tool copied the final epoch's checkpoint; here every improving
  epoch is saved through `tm.checkpoint` so the best by `val/loss` is the registered model. (Tracking requires this.)
- **`train/loss` is rescaled** to the true per-batch mean (above); the built-in tool only wrote the divided number to its log.
- **`val/loss` is the mean over every scored target token of the held-out set** (and so is `val/baseline_loss`), not upstream's mean of
  per-batch means. Upstream's number lets a short last batch weigh as much as a full one (one sequence alone in the last batch
  carried half the weight), and the held-out loader shuffles, so it changed from epoch to epoch for the same weights and the
  best epoch was picked on that noise. Only the reported number (and so the epoch that ships) changes: the held-out set is
  still read through the same shuffled loader, so the training is the built-in tool's.
- **Timeout 24 h**, the SDK's maximum. The built-in tool had the platform's 16 h default. Resources are unchanged: L40S, 24Gi, 3 CPUs.
- **Base weights are baked into the image** from the public Hub (BSD-3-Clause, pinned commits, sha256 checked) instead of
  being fetched from a private mirror at run time. `torch` 2.2.2, `transformers` 4.40.0 and `numpy` 1.26.4 are upstream's
  own pins; the built-in image was built from unpinned installs.
- **`epochs` has a minimum of 1** (the built-in wrapper refused less).
- **The predictor fails loudly.** The built-in wrapper exits 0 when sampling fails and the job then dies later in an
  unrelated step. Here any error fails the job. It also refuses a temperature of 0 (a divide by zero upstream), a
  fractional `kSamples` or `maxLength` (the built-in tool's argparse refused it), and a `maxLength` above the model's context
  window plus one (1025 for every included model): the sampler would generate for most of the run and then die on a
  tensor-shape error, which the built-in wrapper also hid behind exit 0. The built-in tool's safety checks on a
  user-writable model folder (size bounds, architecture and shard-name checks) are not carried over: the predictor loads
  the registered artifact of this tool. The 237-residue seed limit existed to keep an output filename short and is gone.
- **A degenerate sample is dropped, not fatal.** Upstream's `truncate()` raises on a sample with nothing left after the family token (a draw that
  ends in a second family token, say), which killed the whole sampling job. Here it is an empty record, dropped like the built-in processor
  drops empty ones; if every sample is empty the job fails with a message.
- Predictions are rows only: the built-in tool also wrote the sampled FASTA (`samples.fa`), which holds the same sequences.
- The predictor starts on a T4, as the built-in tool does, and cannot climb to a larger GPU on out-of-memory.

## Upstream and licences

- Code: [hugohrban/ProGen2-finetuning](https://github.com/hugohrban/ProGen2-finetuning) at
  `3532e08d2902724e76ce02020555cc85bbaefb3e`, BSD-3-Clause, vendored in `vendor/progen2_finetuning/` (its `LICENSE` is kept
  there). `finetune.py` carries a small optional `tracker` hook (every changed line is marked `TAMARIND`); with no tracker it
  is the upstream file. `models/progen/modeling_progen.py` is a modification of Hugging Face's GPT-J and of
  [salesforce/progen](https://github.com/salesforce/progen) (BSD-3-Clause) and keeps its Apache-2.0 header.
- Weights: `hugohrban/progen2-small` (`43237a0b`), `-medium` (`6f022f76`), `-oas` (`f0ab2489`), BSD-3-Clause per the Hub
  model cards. ProGen2 itself: Nijkamp et al., 2022.
- `pad_mask.py` and `data_prep.py` are ported from Tamarind's `tamarind-utils` (the built-in tool's wrapper).
- Citation: H. Hrban and D. Hoksza, "Protein Family Sequence Generation through ProGen2 Fine-Tuning", IEEE BIBM 2024, doi 10.1109/BIBM62325.2024.10821712.

## Develop locally (CPU, no Docker)

The tests run the real `train.py`, the vendored `finetune.py` and the predictor on CPU. Only the base model is a stand-in:
a 2-layer, 32-wide randomly initialised ProGen with the real ProGen2 vocabulary, built in code (`tests/conftest.py`).
The example FASTA is generated in code too; no data file is committed.

```bash
uv run --python 3.11 \
  --extra-index-url https://download.pytorch.org/whl/cpu --index-strategy unsafe-best-match \
  --with pytest --with torch==2.2.2 --with numpy==1.26.4 --with transformers==4.40.0 --with tqdm --with safetensors \
  --with https://github.com/Tamarind-Bio/tamarind-cli/archive/c8aca7ebf7a488032334caa7f3eb719caeb75183.tar.gz \
  pytest tests -q
```

`tm_track.py` and `dev/check_conformance.py` are shared across the Tamarind finetuning repos and identical in each.
