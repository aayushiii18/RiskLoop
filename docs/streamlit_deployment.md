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

---

## 6. Live Deployment Verification (Streamlit Community Cloud)

- **Live URL:** [https://riskloop-ai.streamlit.app/](https://riskloop-ai.streamlit.app/)
- **Deployment Status:** Deployed and operational on Streamlit Community Cloud.
- **Deployed Runtime:** Python `3.14` (live deployment succeeded on Python `3.14`; `requirements.txt` remains pinned to the Kaggle-validated `3.13.18` package versions).

### Observed NDA Sample Inference (`examples/sample_contract_nda.txt`)

| Metric / Task | Observed Value |
| :--- | :--- |
| **Document Length** | `1,439` characters |
| **Chunks Processed** | `1` |
| **Cap On Liability** (`run_03`, Seed `44`) | `11.427670` (uncalibrated logit delta) |
| **Anti-Assignment** (`run_04`, Seed `42`) | `8.285488` (uncalibrated logit delta) |
| **Termination For Convenience** (`run_07`, Seed `42`) | `11.516329` (uncalibrated logit delta) |

### Manually Confirmed Functional Checks
The following end-to-end workflows were manually verified on the live deployment:
- Warm inference (cached predictor reuse)
- Sample contract selection
- Pasted text input
- File upload (`.txt`)
- JSON result export (`Download JSON Results`)
- Input validation handling

### Scope Distinction
These live checks constitute **functional smoke testing only**. They are **not** a held-out accuracy evaluation, a benchmark of runtime latency or memory usage on Streamlit Community Cloud, or a concurrent/production load test.
