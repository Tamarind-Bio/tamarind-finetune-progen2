# Vendored from tamarind-utils @ 902329d6fde8543587ff656785029af3b68cfbf8: run_scripts/progen2_finetune_pad_masked.py
# (Tamarind code). Changes: the runpy launcher (main) is dropped because train.py calls the vendored finetune.main
# directly; mask_padding_labels and install_pad_masked_loss are unchanged; count_scored_targets is new (it feeds the
# tracker's held-out loss, see train.py).
"""Leave PAD positions out of the ProGen2 training and evaluation loss.

Upstream hugohrban/ProGen2-finetuning (commit 3532e08, vendor/progen2_finetuning/finetune.py) trains on padded batches
with the padding still in the labels:

- finetune.py pads every sequence to a FIXED 1024 tokens with pad_id=0 (<|pad|>).
- train_epoch and evaluate call model(batch, labels=batch).
- modeling_progen.py scores them with a bare CrossEntropyLoss(), whose only ignored label is -100, so the pad id 0 is
  a scored target.

A 300-residue protein is ~300 real targets and ~720 pad targets, so most of the loss (and of every reported train and
eval loss) is the trivially learnable "pad follows pad", and the real-token gradient is scaled down by the same
fraction.

install_pad_masked_loss wraps ProGenForCausalLM.forward so each row's trailing padding in the labels becomes -100, so
train AND eval losses both cover real tokens only. PAD is not the end marker here: data_prep writes
"<|family|>1{seq}2", and the ProGen2 tokenizer maps "1" and "2" to ids 3 and 4 (<|pad|>=0, <|bos|>=1, <|eos|>=2 are
separate added tokens), so the terminator "2" the model must learn to emit is kept. finetune.py's --eval_before_train
pass already trims each row to its non-pad prefix, so for it the mask changes nothing.
"""

from __future__ import annotations

import functools

# finetune.py: tokenizer.enable_padding(direction="right", pad_id=0, pad_token="<|pad|>", length=1024)
PAD_ID = 0
# The only label torch.nn.CrossEntropyLoss() ignores by default.
IGNORE_INDEX = -100


def mask_padding_labels(labels, pad_id: int = PAD_ID):
    """Return a copy of ``labels`` with each row's trailing run of pads set to -100.

    Padding is on the right, so the trailing run is exactly the positions past the row's true
    length. Only the SUFFIX is masked, not "everything from the first pad": familyToken is user
    input, and familyToken="pad" makes every row start with <|pad|> (id 0), which would otherwise
    mask the whole row and turn the loss into NaN. The input tensor is not modified (finetune.py
    passes the same tensor as input_ids and labels).
    """
    real_at_or_after = (labels != pad_id).flip(-1).long().cumsum(dim=-1).flip(-1)
    return labels.masked_fill(real_at_or_after == 0, IGNORE_INDEX)


def count_scored_targets(labels, pad_id: int = PAD_ID) -> int:
    """How many next-token targets the loss of ``model(labels, labels=labels)`` averages over once the padding is masked.

    ProGen shifts the labels by one before the cross entropy (modeling_progen.py), whose mean runs over the positions that
    are not -100; weighing each batch's mean loss by this count gives the mean over every scored target of a set.
    """
    return int((mask_padding_labels(labels, pad_id)[..., 1:] != IGNORE_INDEX).sum())


def install_pad_masked_loss(model_cls, pad_id: int = PAD_ID) -> bool:
    """Wrap ``model_cls.forward`` so a ``labels=`` argument is pad-masked first.

    Idempotent; returns True iff it installed the wrapper. finetune.py passes labels by keyword.
    """
    forward = model_cls.forward
    if getattr(forward, "_tamarind_masks_pad", False):
        return False

    @functools.wraps(forward)
    def forward_with_pad_masked_labels(self, *args, labels=None, **kwargs):
        if labels is not None:
            labels = mask_padding_labels(labels, pad_id)
        return forward(self, *args, labels=labels, **kwargs)

    forward_with_pad_masked_labels._tamarind_masks_pad = True
    model_cls.forward = forward_with_pad_masked_labels
    return True
