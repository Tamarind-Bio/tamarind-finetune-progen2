# Third-party notices

This tool builds on the work below. A licence text that is checked into this repository sits in the path named in the last column. Code and weights that the Dockerfile downloads when the image is built are not stored here, and pip dependencies keep their own licence files.

The files Tamarind wrote in this repository are under the same licence as the project this tool ports, a verbatim copy of `vendor/progen2_finetuning/LICENSE` in the root `LICENSE`. Rows marked OPEN are licence questions nobody has answered.

| Component | Licence | Source | Notes |
|---|---|---|---|
| ProGen2-finetuning (hugohrban/ProGen2-finetuning) | BSD-3-Clause | https://github.com/hugohrban/ProGen2-finetuning | vendored; licence text in `vendor/progen2_finetuning/LICENSE` |
| `models/progen/modeling_progen.py` | Apache-2.0 header (EleutherAI / Hugging Face); derived from salesforce/progen | https://github.com/salesforce/progen | derived-from licence (BSD-3-Clause, Copyright (c) 2022 Salesforce.com, Inc.) in `third_party/ProGen-LICENSE-BSD-3-Clause.txt` |
| ProGen2 weights (hugohrban/progen2-small, -medium, -oas) | BSD-3-Clause (Hugging Face card) | https://huggingface.co/hugohrban | weights; not stored in this repository |
