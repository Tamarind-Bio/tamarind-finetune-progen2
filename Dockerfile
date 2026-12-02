# ProGen2 finetuning. Public base image only; upstream's own pins (src/requirements.txt of
# hugohrban/ProGen2-finetuning @ 3532e08d): torch 2.2.2, transformers 4.40.0, numpy 1.26.4. The built-in tool's image
# was built from unpinned installs, so this is not byte-for-byte that image.
FROM pytorch/pytorch:2.2.2-cuda11.8-cudnn8-runtime

# The SDK from a pinned commit of the public repo: PyPI 0.7.1 lacks tm.log_dataset and @tm.splitter.
RUN pip install --no-cache-dir \
    https://github.com/Tamarind-Bio/tamarind-cli/archive/23aa8b33d5e0af24c53518a4eb9739329696eecf.tar.gz \
    numpy==1.26.4 \
    transformers==4.40.0 \
    safetensors \
    tqdm

# Bake the three finetunable base models (BSD-3-Clause, public Hub, pinned commits, sha256 checked) OUTSIDE /app:
# the uploaded source replaces /app, and the runtime has no network.
COPY bake_weights.py /tmp/bake_weights.py
RUN python /tmp/bake_weights.py /opt/progen2/models && rm /tmp/bake_weights.py

ENV PROGEN2_MODELS_DIR=/opt/progen2/models \
    HF_HUB_OFFLINE=1 \
    TRANSFORMERS_OFFLINE=1 \
    TOKENIZERS_PARALLELISM=false \
    PYTHONUNBUFFERED=1

WORKDIR /app
COPY . /app
