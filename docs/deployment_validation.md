# RiskLoop Deployment & Inference Validation Report

**Artifact:** [`reports/deployment/riskloop_cloud_validation.json`](../reports/deployment/riskloop_cloud_validation.json)
**Validation Date:** `2026-12-31`
**Integration Commit:** `a2971aa508ff24f01d5fad1f506c4066cfca11e3` (validated on baseline `7d110bfdea6cacf0c5b1e9b6c0990d08230defdf` with Phase D.4 patch SHA-256 `9e78003073c7c7eae9941e9efac2b0210030976d37cd8c245a22a27a97935b2b`)
**Hugging Face Repo / Revision:** `aayushiii18/riskloop-representative-checkpoints` @ `def64f6384ce366b08c6b318dcf149837cb30abb`

---

## 1. Benchmark Environment (Kaggle CPU)

Local development RAM (`7.80 GB` total, `< 1.3 GB` available during validation) was below the safety threshold for loading all three `SingleTaskModel` instances concurrently, so full end-to-end CLI/UI benchmarking was performed on a Kaggle CPU notebook.

| Property | Value |
| :--- | :--- |
| **Platform** | Kaggle CPU |
| **CPU Cores** | `4` |
| **Total / Setup-Available RAM** | `31.35 GiB` / `30.09 GiB` |
| **Python** | `3.13.18` |
| **PyTorch** | `2.11.0+cpu` |
| **transformers** | `5.20.2` |
| **huggingface_hub** | `1.33.0` |
| **Streamlit** | `1.69.0` |

---

## 2. Checkpoint Integrity & Safe Loading

All three Condition A reproduced representative checkpoints are hosted on Hugging Face Hub (`aayushiii18/riskloop-representative-checkpoints`) and pinned to revision `def64f6384ce366b08c6b318dcf149837cb30abb`:

| Task | Run / Seed | Remote Filename | Size (bytes) | SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| **Cap On Liability** | `run_03` / `44` | `run_03_best_model.pt` | `438001498` | `8689ef00a0718713f4ae8bdf8b48d3441b5d9a2ccd13ae322185862551c6f674` |
| **Anti-Assignment** | `run_04` / `42` | `run_04_best_model.pt` | `438001498` | `ea6a75254798342e0cc3925dd8adca1ba9b5bb60c6a631ddf14057748c01947c` |
| **Termination For Convenience** | `run_07` / `42` | `run_07_best_model.pt` | `438001498` | `a8a28902ef3dbc28e706135e8599f01cfa8c0e9c4c05cc081818e3027deda119` |

`ModelLoader` (`src/riskloop/inference/loader.py`) enforces:
- Resolution order: explicit local override → canonical local path → local reproduction fallback → Hugging Face remote fallback (when `allow_remote=True`).
- Byte size and SHA-256 verification on remotely resolved checkpoints prior to deserialization.
- Safe deserialization via `torch.load(ckpt_p, map_location="cpu", weights_only=True)` with no `weights_only=False` fallback.
- Strict state dict loading via `model.load_state_dict(state_dict, strict=True)` before moving to the selected device and calling `model.eval()`.
- No silent fallback to untrained weights.

---

## 3. Measured CPU Performance & Memory Usage

Measured on a single `621`-character synthetic contract (`1` chunk of `512` tokens max):

| Measurement | Latency | Peak RSS | Notes |
| :--- | ---: | ---: | :--- |
| **Initial CLI run** (cold process, HF download/verify + load + predict) | `48.49 s` | `2.23 GiB` | `48.489353 s` / `2.228931 GiB` |
| **Offline CLI run** (cached checkpoints, cold process) | `26.85 s` | `2.14 GiB` | `26.852968 s` / `2.136337 GiB`; output identical (`true`) |
| **Predictor initialization** (`RiskLoopPredictor`) | `15.23 s` | — | `15.229228 s` |
| **Warm model inference (5 runs)** | Mean `2.96 s` / Median `2.96 s` | — | `[2.956, 2.955, 2.951, 3.003, 2.956] s` |
| **Initial Streamlit run** | `14.46 s` | — | `14.464616 s` |
| **Repeated Streamlit run** (cached `@st.cache_resource`) | `3.16 s` | — | `3.156491 s` |

---

## 4. CLI / UI Equivalence & Synthetic Output

- **Offline CLI vs. initial CLI output:** Identical (`offline_cli_identical: true`).
- **Streamlit UI vs. CLI output:** Identical (`ui_cli_equivalence: true`).
- Synthetic smoke-test predictions (`model_score` is an uncalibrated logit delta, not a probability):

| Task | Detected | `model_score` | Offsets | Model (Seed) |
| :--- | :---: | ---: | :---: | :--- |
| **Cap On Liability** | `true` | `9.578703` | `[149 .. 298]` | `run_03` (`44`) |
| **Anti-Assignment** | `true` | `7.279891` | `[311 .. 416]` | `run_04` (`42`) |
| **Termination For Convenience** | `true` | `8.224779` | `[446 .. 548]` | `run_07` (`42`) |

---

## 5. Regression Test Results (Split Across Environments)

Tests were validated across two environments (not as a single 91/91 run):

- **Kaggle CPU environment:** **87 passed, 4 failed** (out of `91` collected), including all **26 inference tests**. The 4 failures occurred solely because the gitignored raw and processed CUAD dataset files (`data/raw/CUAD_v1.json`, `data/processed/*_chunks.json`) were absent on Kaggle.
- **Local environment (targeted dataset-dependent check):** The remaining **4 dataset-dependent tests** passed locally in **`84.74 s`**:
  - `tests/test_cuad_audit.py::test_inspect_cuad_schema`
  - `tests/test_cuad_audit.py::test_compute_cuad_sparsity_audit_structure`
  - `tests/test_cuad_audit.py::test_per_task_metrics_and_concentration`
  - `tests/test_preprocessing.py::test_processed_dataset_files_integrity`

---

## 6. Limitations

- Single synthetic contract benchmark (`621` chars, `1` chunk); not a multi-document accuracy evaluation.
- No concurrent user or high-load benchmarking was performed.
- Phase 6 final test evaluation was **not** rerun; no persisted `phase6_test_evaluation.json` exists in this repository (`reports/experiments/phase6_provenance.md`).
- All three `SingleTaskModel` instances remain cached in memory inside `RiskLoopPredictor.loaded_models` once a full prediction executes (`~2.1–2.2 GiB` peak RSS on CPU).
