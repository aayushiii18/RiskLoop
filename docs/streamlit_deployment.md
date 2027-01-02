# Streamlit Community Cloud CPU Deployment Guide

## 1. Deployment Entrypoint & Repository Settings

- **Repository:** `https://github.com/aayushiii18/RiskLoop`
- **Branch:** `main`
- **Main file path (entrypoint):** `app.py`
- **Streamlit config:** `.streamlit/config.toml` (`server.maxUploadSize = 1`, `browser.gatherUsageStats = false`, light enterprise theme)
- **Dependency file:** `requirements.txt` (minimal CPU-only deployment manifest)

---

## 2. Dependencies & Python Version Compatibility

`requirements.txt` installs CPU-only PyTorch via `--extra-index-url https://download.pytorch.org/whl/cpu` and pins the runtime versions validated on Kaggle CPU (`reports/deployment/riskloop_cloud_validation.json`):

| Package | Version | Reason |
| :--- | :--- | :--- |
| `torch` | `2.11.0+cpu` | Validated CPU-only wheel (avoids multi-GB CUDA dependencies) |
| `transformers` | `5.20.2` | Validated Legal-BERT tokenizer and `BertModel` loader |
| `huggingface_hub` | `1.33.0` | Validated pinned-revision checkpoint download & caching |
| `streamlit` | `1.69.0` | Validated UI runtime for `app.py` |
| `numpy` | `>=1.21.0` | Core numerical dependency imported by `riskloop` |

- **Recommended deployment Python version:** `3.13` (matches the verified Kaggle Linux CPU environment, Python `3.13.18`, where all pinned versions above ran end-to-end). Python `3.10.6` was also tested locally on Windows with newer `torch`/`transformers` versions. Python `3.11` and `3.12` were not directly tested with these exact pins.

---

## 3. Environment Variables & Secrets

No authentication tokens are required for runtime inference because both `nlpaueb/legal-bert-base-uncased` and `aayushiii18/riskloop-representative-checkpoints` (pinned to revision `def64f6384ce366b08c6b318dcf149837cb30abb`) are **public**.

- Optional: set `HF_HUB_OFFLINE=1` only after checkpoints and Legal-BERT files are already present in the container cache.
- Never commit `.env` or `.streamlit/secrets.toml` (both are excluded in `.gitignore`).

---

## 4. Cold-Start Behavior

- App startup does **not** download checkpoints (`allow_remote=False` in `app.py`).
- On the **first** click of **Analyze Contract**, `ModelLoader` lazily downloads the three `SingleTaskModel` checkpoints (`438,001,498` bytes each, ~`1.31 GB` total) from Hugging Face at the pinned revision and verifies byte size and SHA-256 digests before loading with `weights_only=True` and `strict=True`.
- Subsequent analyses reuse the cached `@st.cache_resource` `RiskLoopPredictor` instance in memory.
- Reference Kaggle CPU timings (`docs/deployment_validation.md`):
  - Cold CLI (download/verify + load + predict): `48.49 s`
  - Offline cached CLI (cold process): `26.85 s`
  - Warm model inference (mean of 5 runs): `2.96 s`

---

## 5. Known Memory Limitations & Deployment Risks

- **Peak RSS footprint:** All three `SingleTaskModel` instances remain cached in memory inside `RiskLoopPredictor.loaded_models` once a full analysis completes (`2.23 GiB` cold / `2.14 GiB` offline peak RSS on Kaggle CPU).
- **Streamlit Community Cloud risk:** Free-tier containers typically have tight RAM ceilings (often ~`1 GB`–`2 GB`), which may trigger **out-of-memory (OOM) kills** when loading all three Legal-BERT models simultaneously.
  - For reliable public hosting without code changes, deploy on a CPU container with at least **4 GB RAM** (minimum recommended) or implement sequential model unloading/reloading in a future optimization phase.
- **Public demo privacy:** Use only non-confidential, synthetic, or sample contracts in public deployments.
