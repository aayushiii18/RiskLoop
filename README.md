# RiskLoop — Contract-Risk Evaluation Framework on CUAD

[![RiskLoop CI](https://github.com/aayushiii18/RiskLoop/actions/workflows/ci.yml/badge.svg)](https://github.com/aayushiii18/RiskLoop/actions/workflows/ci.yml)

**Live Demo:** [riskloop-ai.streamlit.app](https://riskloop-ai.streamlit.app/) — interactive contract clause detection powered by verified Condition A Legal-BERT checkpoints hosted on Hugging Face Hub (`docs/streamlit_deployment.md`).

**RiskLoop** is a controlled machine learning evaluation framework built on the **Contract Understanding Atticus Dataset (CUAD)** to test whether a shared multi-task Legal-BERT representation improves contract clause risk detection over independent single-task models—under strict contract-level splitting, configuration locking, and test-set isolation controls.

> **Research Status:** Exploratory evaluation framework adhering to **RiskLoop SRD v1.1**. Phase 5C validation decision analysis is complete and preserved (`reports/experiments/decision_analysis.json`), showing that the joint multi-task architecture triggered the pre-registered regression veto across all three tasks. Original Phase 5B checkpoints were not persisted from ephemeral container storage (`reports/experiments/phase6_provenance.md`); protocol-faithful reproduced Condition A checkpoints (`run_03`, `run_04`, `run_07`) are hosted on Hugging Face (`aayushiii18/riskloop-representative-checkpoints` @ `def64f6384ce366b08c6b318dcf149837cb30abb`) and validated in [`docs/deployment_validation.md`](docs/deployment_validation.md). This framework is **not** a production legal review tool.

---

## Table of Contents

1. [Project Overview & Core Research Question](#1-project-overview--core-research-question)
2. [Problem Statement & Motivation](#2-problem-statement--motivation)
3. [Architecture & Experimental Workflow](#3-architecture--experimental-workflow)
4. [Dataset & Preprocessing](#4-dataset--preprocessing)
5. [Single-Task vs. Multi-Task Methodology](#5-single-task-vs-multi-task-methodology)
6. [Model & Training Configuration](#6-model--training-configuration)
7. [Reproducibility Controls & SHA-256 Config Integrity](#7-reproducibility-controls--sha-256-config-integrity)
8. [Evaluation Methodology & Adoption Protocol](#8-evaluation-methodology--adoption-protocol)
9. [Verified Validation Results & Provenance](#9-verified-validation-results--provenance)
10. [Installation & Execution](#10-installation--execution)
11. [Testing & Verification](#11-testing--verification)
12. [Repository Structure](#12-repository-structure)
13. [Technical Stack](#13-technical-stack)
14. [Limitations & Future Directions](#14-limitations--future-directions)
15. [Citation, Attribution & License](#15-citation-attribution--license)

---

## 1. Project Overview & Core Research Question

RiskLoop isolates the **representation sharing variable** in legal span-extraction models while holding dataset splits, tokenization, optimization hyperparameters, and evaluation rules constant:

> **Core Research Question:** *Does a shared representation trained using a joint multi-task model (**Condition B**) provide a material practical benefit over separate single-task models (**Condition A**), without causing unacceptable regression on other tasks?*

To answer this without confounding parameter sweeps, RiskLoop executes a **12-run experimental matrix** governed by **RiskLoop SRD v1.1** (`docs/software_design_document.md`, `docs/traceability_matrix.md`):
- **Condition A (Single-Task Baselines):** 3 independent models $\times$ 3 random seeds (`42, 43, 44`) = **9 runs**
- **Condition B (Shared Multi-Task Model):** 1 shared encoder with 3 task heads $\times$ 3 random seeds (`42, 43, 44`) = **3 runs**

---

## 2. Problem Statement & Motivation

Commercial contracts in CUAD are long and heavily imbalanced:
- **509 of 510 contracts (99.8%)** exceed the 512-token context limit of BERT-family encoders (median length: 33,143 characters; 90th percentile: 122,117 characters), making sliding-window chunking mandatory (`docs/preprocessing_config_lock.md`).
- Across all 510 contracts (`20,971` total 512/256-stride chunks), target risk clauses appear in only **1.8% to 4.2%** of chunks per task.
- Splitting at the chunk level instead of the contract level leaks document phrasing and boilerplate across train/val/test partitions, artificially inflating scores.

RiskLoop addresses these pitfalls by treating **experimental hygiene** as first-class code: contract-level partitioning, pre- and post-split sparsity gates, immutable configuration hashing, pre-committed adoption margins, and single-pass test-set isolation.

---

## 3. Architecture & Experimental Workflow

```mermaid
flowchart TD
    A["CUAD_v1.json (510 Contracts, 41 Tasks)<br/>data/raw/CUAD_v1.json"]
    B["Data Discovery & Pre-Split Sparsity Audit<br/>src/riskloop/data/discovery.py<br/>33/41 tasks pass (>=41 pos contracts)"]
    C["Contract-Level Deterministic Splitter<br/>src/riskloop/data/splitter.py & leakage.py<br/>Seed 42: 357 Train / 76 Val / 77 Test (0 overlap)"]
    D["Post-Split Sparsity Gate<br/>reports/post_split_sparsity_audit.json<br/>Train>=25, Val>=8, Test>=8 pos contracts"]
    E["Sliding-Window Preprocessing (512 max, 256 stride)<br/>src/riskloop/data/preprocessing.py<br/>Train: 2,738 chunks (Option B K=4) | Val: 3,193 | Test: 3,178"]
    F["Pre-Experiment Config Lock & Drift Check<br/>src/riskloop/config/schema.py & trainer.py<br/>SHA-256 config hash + MappingProxyType freeze"]

    G["Condition A: SingleTaskModel<br/>3 tasks x 3 seeds = 9 runs"]
    H["Condition B: MultiTaskModel<br/>1 shared encoder + 3 heads x 3 seeds = 3 runs"]

    I["Phase 5C Validation Adoption Engine<br/>src/riskloop/evaluation/adoption.py & decision.py<br/>Stage 1 Stats -> Stage 2A (+2.0pp) -> Stage 2B (-0.5pp Veto)"]
    J["Representative Model Selection<br/>src/riskloop/evaluation/selection.py<br/>Condition A median seed / Condition B min rank-sum"]
    K["Phase 6 Single-Pass Test Isolation<br/>src/riskloop/evaluation/test_evaluator.py<br/>6 pre-flight gates, touched once post-freeze"]
    L["Inference CLI & Streamlit Demo<br/>scripts/predict_contract.py & app.py"]

    A --> B --> C --> D --> E --> F
    F --> G --> I
    F --> H --> I
    I --> J --> K
    J --> L
```

---

## 4. Dataset & Preprocessing

All dataset properties below are verified against `reports/cuad_sparsity_audit.md`, `reports/post_split_sparsity_audit.json`, `docs/preprocessing_config_lock.md`, and `src/riskloop/data/preprocessing.py`.

### Task Selection & Contract-Level Splits
From the 41 CUAD v1 categories, 33 met the pre-split feasibility threshold ($\ge 41$ positive contracts). RiskLoop locked three distinct contractual risk dimensions (`data/splits/contract_split_map.json`, seed `42`, **0** cross-split leakage):

| Selected Task | Risk Dimension | Train Pos (of 357) | Val Pos (of 76) | Test Pos (of 77) | Total Pos Spans |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **Cap On Liability** | Liability / exposure | 198 | 39 | 38 | 672 |
| **Anti-Assignment** | Transfer / assignment restriction | 257 | 61 | 56 | 654 |
| **Termination For Convenience** | Exit-right / cancellation | 123 | 28 | 32 | 246 |

All three tasks passed the post-split sparsity gate (`>=25` train, `>=8` val, `>=8` test positive contracts).

### Tokenization, Sliding Windows & Negative Sampling
- **Tokenizer:** `nlpaueb/legal-bert-base-uncased` fast tokenizer (`use_fast=True`).
- **Windowing:** `MAX_SEQ_LENGTH = 512` (`510` text tokens + `[CLS]` + `[SEP]`), `DOC_STRIDE = 256` tokens (50% overlap). Verified containment across all 1,572 positive spans is **99.62%** (`1,566 / 1,572` spans fully contained in at least one window).
- **Training Target Policy (`first_span`):** `CUADChunkDataset` supervises Cross-Entropy loss on `spans[0]` per positive chunk while preserving 100% of gold spans in the preprocessed JSON files; negative chunks target `[CLS]` (`start=0, end=0`).
- **Negative Sampling (Train only):** Option B (`K = 4` negative chunks per contract, deterministic seed `42`) reduces training size from `14,602` raw chunks to **`2,738`** chunks (`1,380` union-positive + `1,358` sampled union-negative). Validation (**`3,193`** chunks) and test (**`3,178`** chunks) retain 100% of sliding windows without downsampling.

---

## 5. Single-Task vs. Multi-Task Methodology

Both architectures share the identical `nlpaueb/legal-bert-base-uncased` encoder (`768` hidden size, `12` layers, `12` attention heads, `dropout=0.1`) and identical head initialization ($\text{weight} \sim \mathcal{N}(0, 0.02)$, $\text{bias} = 0$):

| Aspect | Condition A (`SingleTaskModel`) | Condition B (`MultiTaskModel`) |
| :--- | :--- | :--- |
| **Module** | `src/riskloop/models/single_task.py` | `src/riskloop/models/multi_task.py` |
| **Architecture** | Independent encoder + 1 `nn.Linear(768, 2)` head | 1 shared encoder + `nn.ModuleDict` of 3 `nn.Linear(768, 2)` heads |
| **Parameters** | `109,483,778` per model (`109,482,240` encoder + `1,538` head) | `109,486,854` total (`109,482,240` encoder + `4,614` for 3 heads) |
| **Training Loss** | $(\mathcal{L}_{\text{start}} + \mathcal{L}_{\text{end}}) / 2$ | Sum of $(\mathcal{L}_{\text{start}} + \mathcal{L}_{\text{end}}) / 2$ across all 3 tasks |
| **Runs Executed** | 9 runs (3 tasks $\times$ seeds `42, 43, 44`) | 3 runs (1 joint model $\times$ seeds `42, 43, 44`) |

### Logit-to-Score Decoding
Implemented in `evaluate_chunk_span_logits` (`src/riskloop/experiment/trainer.py`) and `decode_inference_chunk_logits` (`src/riskloop/inference/predictor.py`):
1. Mask padding tokens (`attention_mask == 0`) with `-10000.0`.
2. Compute no-answer score at `[CLS]`: $\text{no\_answer\_score} = s[0] + e[0]$.
3. Search valid document spans $1 \le i \le j \le 510$ with $j - i \le 256$: $\text{max\_span\_score} = \max_{i,j} (s[i] + e[j])$.
4. Output uncalibrated score: $\text{model\_score} = \text{max\_span\_score} - \text{no\_answer\_score}$, binarized at threshold $T = 0.0$ during Phase 5B/5C/6 (`model_score >= 0.0`).

---

## 6. Model & Training Configuration

Verified against `LOCKED_TRAINING_CONFIG` in `src/riskloop/experiment/trainer.py` and `docs/phase_5a_architecture_design.md`:

| Parameter | Locked Value |
| :--- | :--- |
| **Backbone** | `nlpaueb/legal-bert-base-uncased` |
| **Max Sequence Length / Stride** | `512` tokens / `256` tokens |
| **Selected Tasks** | `Cap On Liability`, `Anti-Assignment`, `Termination For Convenience` |
| **Random Seeds** | `[42, 43, 44]` |
| **Optimizer & Schedule** | `AdamW` (`weight_decay = 0.01`), linear warmup (`warmup_ratio = 0.10`) |
| **Learning Rate** | `3e-5` |
| **Epochs** | `4` |
| **Effective Batch Size** | `16` (`per_device_train_batch_size = 8`, `gradient_accumulation_steps = 2`) |
| **Mixed Precision** | FP16 with `GradScaler` on CUDA; FP32 on CPU |
| **Checkpoint Selection** | Max validation `class_1_f1` (tie-breaker: earlier epoch) |

---

## 7. Reproducibility Controls & SHA-256 Config Integrity

RiskLoop implements four complementary integrity safeguards:

1. **SHA-256 Config Locking (`src/riskloop/config/schema.py`):** `LockedConfig` and `compute_config_hash()` serialize configuration sections (`tasks`, `splitting`, `data_audit`, `preprocessing`, `model`, `training`, `evaluation`) with `json.dumps(..., sort_keys=True)`—excluding `config_hash` and `locked_status`—to produce a deterministic SHA-256 digest. `verify_hash()` fails if any parameter is mutated post-lock. *(Note: `config/config_template.json` holds the unlocked schema template, while training enforces `LOCKED_TRAINING_CONFIG` via Python `MappingProxyType` immutability in `trainer.py`.)*
2. **Cross-Condition Drift Detection (`verify_config_drift` / `scripts/verify_config_drift.py`):** Verifies zero parameter drift between Condition A and Condition B across all shared sections and `model.backbone_name`.
3. **Contract-Level Leakage Gate (`src/riskloop/data/leakage.py` / `scripts/check_leakage.py`):** Verifies that every contract ID maps to a single partition in `data/splits/contract_split_map.json`.
4. **Deterministic Seeding & Test Set SHA-256 Provenance:** `set_seed()` (`src/riskloop/utils/reproducibility.py`) and `seed_worker()` lock Python, NumPy, PyTorch, and cuDNN determinism flags; `reports/experiments/phase6_provenance.json` records the SHA-256 digest of `data/processed/test_chunks.json` (`44c42d672685d1851efe33e5aecb6f603e1c2e1446b99bc33e985fc64d56d185`).

---

## 8. Evaluation Methodology & Adoption Protocol

### Metrics (`src/riskloop/evaluation/metrics.py`)
- **Primary Validation Metric:** Chunk-level positive-class F1 (`class_1_f1`).
  > **Metric Disclosure (`PRIMARY_METRIC_DISCLOSURE`):** `class_1_f1` measures binary clause-presence detection at the chunk level; it does not by itself measure exact token/character span boundary accuracy.
- **Secondary Metrics:** Per-class precision, recall, F1, `macro_f1`, confusion matrix `[[TN, FP], [FN, TP]]`, `roc_auc`, and `pr_auc`.

### Validation-Only Adoption Rules (`src/riskloop/evaluation/adoption.py`)
No p-values or hypothesis tests are used on 3-seed stochastic runs (`NFR-01`..`NFR-03`). All architecture decisions are frozen on validation chunks before touching the test set:
1. **Stage 1 (Descriptive Reporting):** Compute `runs`, `mean`, `median`, `min`, `max`, and `range` across seeds `42, 43, 44`.
2. **Stage 2A (Practical Improvement):** Adopt Condition B for a task iff $\text{Median}(B) - \text{Median}(A) > 0.02$ (`+2.0 pp`) **AND** $\ge 2/3$ Condition B runs strictly exceed $\max(A)$.
3. **Stage 2B (Cross-Task Non-Regression Veto):** Flag regression if $\text{Median}(A) - \text{Median}(B) > 0.005$ (`0.5 pp`). Trigger a **global veto** of Condition B iff $\ge 2/3$ Condition B runs fall strictly below $\min(A)$; otherwise disclose as ambiguous without auto-veto.
4. **Representative Model Selection (`src/riskloop/evaluation/selection.py`):** Condition A selects the median validation seed (`tie-breaker: lowest seed`); Condition B selects the seed with the lowest sum of task ranks.

---

## 9. Verified Validation Results & Provenance

### Phase 5C Validation Decision Results (`reports/experiments/decision_analysis.json`)
Evaluated strictly on the **3,193 validation chunks** (with test set isolation verified):

| Task | Cond A Runs (Seeds 42, 43, 44) | Cond A Median | Cond B Runs (Seeds 42, 43, 44) | Cond B Median | Median Diff ($B - A$) | Stage 2B Veto? | Final Adoption |
| :--- | :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **Cap On Liability** | `0.7819`, `0.8128`, `0.7918` | **0.7918** | `0.7153`, `0.7076`, `0.6382` | 0.7076 | `-0.0843` (`3/3 < Min A`) | **Yes** | **Condition A** (`run_03`, Seed 44) |
| **Anti-Assignment** | `0.7718`, `0.8047`, `0.7413` | **0.7718** | `0.7110`, `0.7884`, `0.7157` | 0.7157 | `-0.0561` (`2/3 < Min A`) | **Yes** | **Condition A** (`run_04`, Seed 42) |
| **Termination For Convenience** | `0.6667`, `0.6241`, `0.7068` | **0.6667** | `0.5802`, `0.5839`, `0.6173` | 0.5839 | `-0.0828` (`3/3 < Min A`) | **Yes** | **Condition A** (`run_07`, Seed 42) |

**Outcome:** `joint_architecture_vetoed: true`. Under the locked training setup (unweighted summed multi-task loss), shared representation learning underperformed separate single-task baselines on every task, triggering Stage 2B veto across all three tasks. All tasks adopted **Condition A**.

### Phase 6 Test Evaluation Provenance (`reports/experiments/phase6_provenance.md` | [`docs/phase6_recovery_audit.md`](docs/phase6_recovery_audit.md))
- **Original Checkpoint Availability:** `UNAVAILABLE` — the original Phase 5B representative binaries (`run_03`, `run_04`, `run_07`) were written to ephemeral container storage (`/kaggle/working/RiskLoop/reports/experiments/run_XX/`) and not persisted to Git or an external artifact store.
- **Available Reproduced Checkpoints:** Verified **protocol-faithful reproduced** Condition A checkpoints (`run_03`, `run_04`, `run_07`) are hosted on Hugging Face Hub (`aayushiii18/riskloop-representative-checkpoints` @ `def64f6384ce366b08c6b318dcf149837cb30abb`) with verified SHA-256 digests (see Section 10 and [`docs/phase6_recovery_audit.md`](docs/phase6_recovery_audit.md)).
- **Final Test Evaluation Artifact Status:** **Missing** — no persisted `phase6_test_evaluation.json` or test-set evaluation log was recovered across local directories, the three Kaggle datasets, or conversation records. Only historical Phase 5C validation figures are published as verified evaluation metrics in this repository and in `app.py`; unverified test metrics are intentionally omitted.

---

## 10. Installation & Execution

### 1. Environment Setup
Requires Python `>= 3.9`:

```bash
git clone https://github.com/aayushiii18/RiskLoop.git
cd RiskLoop
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# Core package + test dependencies (from pyproject.toml)
pip install -e ".[dev]"

# Inference / ML dependencies (torch, transformers, huggingface_hub)
pip install -e ".[ml]"

# Streamlit demo UI dependency
pip install -e ".[ui]"

# Everything (ml + ui + dev)
pip install -e ".[all]"
```

> **Note:** Core `dependencies` in `pyproject.toml` are intentionally lightweight (`numpy`, `scikit-learn`, `pydantic`, `typing-extensions`). Optional extras provide `[ml]` (`torch`, `transformers`, `huggingface_hub`), `[ui]` (`streamlit`), `[dev]` (`pytest`, `pytest-cov`), and `[all]`.

### 2. Raw Dataset Setup (For Preprocessing / Audits Only)
CUAD v1 (`CUAD_v1.json`) is excluded from Git via `.gitignore` (`data/raw/*`). To run data audits or preprocessing locally:
1. Download `CUAD_v1.zip` from Zenodo DOI [`10.5281/zenodo.4595826`](https://doi.org/10.5281/zenodo.4595826) (see `data/raw/README.md`).
2. Extract `CUAD_v1.json` to `data/raw/CUAD_v1.json`.

### 3. Verification & Experiment Scripts

```bash
# Check contract split map for cross-partition leakage
python scripts/check_leakage.py --split-map data/splits/contract_split_map.json

# Verify zero parameter drift between two locked JSON configs
python scripts/verify_config_drift.py --config-a <path_a.json> --config-b <path_b.json>

# Generate Phase 5C decision analysis from official 12-run scores
python scripts/generate_decision_analysis.py

# Run Phase 6 test evaluation (requires reproduced checkpoints and data/processed/test_chunks.json)
python scripts/run_phase6_test_evaluation.py
```

### 4. Inference CLI, Streamlit UI & Hugging Face Checkpoint Loading

`ModelLoader` (`src/riskloop/inference/loader.py`) resolves Condition A representative checkpoints (`run_03`, `run_04`, `run_07`) in the following strict priority order:

1. Explicit local override (`checkpoint_overrides`)
2. Canonical local path (`reports/experiments/run_XX/best_model.pt`)
3. Local reproduction fallback (`reports/reproductions/phase5b_reproduction_v2/run_XX/best_model.pt`)
4. **Automatic lazy Hugging Face Hub fallback** (`aayushiii18/riskloop-representative-checkpoints` pinned to revision `def64f6384ce366b08c6b318dcf149837cb30abb`)

Remote downloads are cached via the standard Hugging Face cache (`~/.cache/huggingface/hub/`), verified against expected byte size (`438,001,498` bytes each) and SHA-256 digests before loading, deserialized safely with `torch.load(..., map_location="cpu", weights_only=True)`, and loaded strictly with `model.load_state_dict(..., strict=True)`. Missing, corrupted, or incompatible checkpoints raise clear errors—there is **no** silent fallback to untrained weights.

| Task | Run / Seed | Remote Filename | Expected SHA-256 |
| :--- | :--- | :--- | :--- |
| **Cap On Liability** | `run_03` / `44` | `run_03_best_model.pt` | `8689ef00a0718713f4ae8bdf8b48d3441b5d9a2ccd13ae322185862551c6f674` |
| **Anti-Assignment** | `run_04` / `42` | `run_04_best_model.pt` | `ea6a75254798342e0cc3925dd8adca1ba9b5bb60c6a631ddf14057748c01947c` |
| **Termination For Convenience** | `run_07` / `42` | `run_07_best_model.pt` | `a8a28902ef3dbc28e706135e8599f01cfa8c0e9c4c05cc081818e3027deda119` |

```bash
# CLI prediction (auto-downloads & verifies checkpoints from Hugging Face on first run)
python scripts/predict_contract.py --file examples/sample_contract_nda.txt

# Or pass --checkpoint_dir to point to local checkpoints
python scripts/predict_contract.py --file examples/sample_contract_services.txt --checkpoint_dir <dir> --json

# Run offline once checkpoints and Legal-BERT tokenizer/backbone are cached
HF_HUB_OFFLINE=1 python scripts/predict_contract.py --file examples/sample_contract_nda.txt --json

# Launch Streamlit demo UI (startup check does not trigger remote downloads)
streamlit run app.py
```

- **Device Selection:** `ModelLoader` automatically selects CUDA if `torch.cuda.is_available()`, otherwise CPU; callers may pass `device="cpu"` or `device="cuda"` explicitly.
- **Offline Caching:** After the first successful download, subsequent runs reuse the local Hugging Face cache. Set `HF_HUB_OFFLINE=1` to forbid network requests during inference.
- **Cloud Validation & Benchmarks:** See [`docs/deployment_validation.md`](docs/deployment_validation.md) and [`reports/deployment/riskloop_cloud_validation.json`](reports/deployment/riskloop_cloud_validation.json) for measured CPU latency, peak RSS (`~2.1–2.2 GiB`), and CLI/UI equivalence.

---

## 11. Testing & Verification

Run the test suite from the repository root:

```bash
pytest -v
# If locust is installed in your global environment and interferes with pytest collection:
pytest -p no:locust -v
```

### Automated CI & Test Scope
The test suite contains **118 tests across 18 modules**:
- **Automated GitHub Actions CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)):** Runs on `ubuntu-latest` with Python `3.13` and CPU-only PyTorch (`requirements.txt` + `.[dev]`), executing:
  ```bash
  python -m pytest --ignore=tests/test_cuad_audit.py -k "not test_processed_dataset_files_integrity" -v
  ```
  - Covers **114 tests** (standalone protocol/config/evaluation tests, mocked ML/inference tests, deterministic chunk-selection/boundary regression tests, and Streamlit UI helper/`AppTest` tests in `tests/test_app_helpers.py`).
  - Verified passing in PR #2 CI run [`53309095288`](https://github.com/aayushiii18/RiskLoop/actions/runs/53309095288) (`114 passed, 1 deselected, 32 warnings in 17.73s`; total job `1m29s`, conclusion: `success`).
  - Historical first CI run [`53286954295`](https://github.com/aayushiii18/RiskLoop/actions/runs/53286954295) passed with its original `110`-test scope (`90s` total job duration, conclusion: `success`).
- **4 dataset-dependent tests excluded from CI** (require gitignored CUAD v1 files not stored in Git; passed locally in **`84.74s`**):
  - `tests/test_cuad_audit.py` (3 tests): requires `data/raw/CUAD_v1.json`.
  - `tests/test_preprocessing.py::test_processed_dataset_files_integrity` (1 test): requires `data/processed/{train,val,test}_chunks.json`.

---

## 12. Repository Structure

```
RiskLoop/
├── app.py                                  # Streamlit portfolio demo interface
├── pyproject.toml                          # Package metadata, core deps, pytest config
├── RiskLoop_SRD_v1.1.docx                  # Requirements baseline specification (SRD v1.1)
├── config/
│   └── config_template.json                # Pre-experiment locked config JSON template
├── data/
│   ├── raw/README.md                       # CUAD v1 metadata, Zenodo DOI, CC BY 4.0 license
│   ├── processed/                          # Gitignored processed train/val/test chunk JSONs
│   └── splits/contract_split_map.json      # Locked 510-contract split map (Seed 42)
├── docs/
│   ├── software_design_document.md         # System design document (SDD v1.0)
│   ├── traceability_matrix.md              # SRD FR/NFR traceability matrix
│   ├── task_selection_analysis.md          # Phase 3 task selection analysis
│   ├── experiment_lock_draft.md            # Pre-experiment lock documentation
│   ├── preprocessing_design.md             # Sliding-window & offset alignment design
│   ├── preprocessing_config_lock.md        # Locked preprocessing stats & negative sampling analysis
│   ├── phase_5a_architecture_design.md     # Model architecture & logit decoding freeze spec
│   ├── deployment_validation.md            # Cloud CPU benchmark, memory, & integrity report
│   ├── phase6_recovery_audit.md            # Phase 6 provenance & recovery audit closure
│   └── streamlit_deployment.md             # Streamlit Community Cloud deployment guide & live record
├── examples/
│   ├── sample_contract_nda.txt             # Sample NDA contract for CLI/UI testing
│   └── sample_contract_services.txt        # Sample services agreement for CLI/UI testing
├── reports/
│   ├── cuad_sparsity_audit.{json,md}       # Phase 2 CUAD 41-task sparsity audit
│   ├── phase3_task_selection_evidence.*    # Phase 3 task selection evidence
│   ├── post_split_sparsity_audit.json      # Locked post-split task gate verification
│   ├── deployment/
│   │   └── riskloop_cloud_validation.json  # Preserved Kaggle CPU deployment validation artifact
│   └── experiments/
│       ├── decision_analysis.json          # Official 12-run Phase 5C validation decision artifact
│       └── phase6_provenance.{json,md}     # Phase 6 checkpoint availability & provenance record
├── scripts/                                # Audit, leakage, drift, inference, and Phase 6 scripts
├── src/riskloop/
│   ├── config/schema.py                    # LockedConfig, SHA-256 hashing, drift verification
│   ├── data/                               # discovery, splitter, leakage, audit, preprocessing, dataset
│   ├── models/                             # SingleTaskModel (Condition A) & MultiTaskModel (Condition B)
│   ├── experiment/                         # 12-run matrix runner & locked training loop
│   ├── evaluation/                         # metrics, adoption rules, model selection, test_evaluator
│   ├── inference/                          # ModelLoader & RiskLoopPredictor
│   └── utils/reproducibility.py            # Seed & deterministic cuDNN utilities
└── tests/                                  # 17 test modules (91 tests)
```

---

## 13. Technical Stack

| Layer | Technology |
| :--- | :--- |
| **Language** | Python `>= 3.9` |
| **Deep Learning / NLP** | PyTorch, Hugging Face `transformers` (`nlpaueb/legal-bert-base-uncased`) |
| **Evaluation & Data** | NumPy, scikit-learn |
| **Config & Validation** | Pydantic v2, Python `hashlib` (SHA-256), `MappingProxyType` |
| **Interactive UI** | Streamlit (`app.py`) |
| **Testing** | `pytest` |

---

## 14. Limitations & Future Directions

- **Chunk-level binary primary metric:** `class_1_f1` evaluates chunk-level clause presence rather than exact token/character span F1 or Exact Match (EM). Future evaluation should pair presence F1 with token-level overlap / Jaccard span evaluation across full contracts.
- **Unweighted multi-task loss:** Condition B summed unweighted Cross-Entropy losses across tasks with uneven positive prevalences (`1.8%`–`4.2%`), which likely contributed to negative transfer and the Stage 2B veto. Exploring loss weighting, gradient balancing (e.g., GradNorm / PCGrad), or task-specific adapter layers is a natural follow-up.
- **Checkpoint persistence & Phase 6 metrics:** Original Phase 5B binaries (`run_03`, `run_04`, `run_07`) from Kaggle ephemeral storage are unavailable. Protocol-faithful reproduced weights are now hosted and SHA-256-verified on Hugging Face Hub (`aayushiii18/riskloop-representative-checkpoints` @ `def64f6384ce366b08c6b318dcf149837cb30abb`), but no persisted Phase 6 final test-evaluation JSON exists in this repository (`reports/experiments/phase6_provenance.md`).
- **Deployment memory footprint:** All three `SingleTaskModel` instances remain cached in memory after a full contract prediction (`~2.1–2.2 GiB` peak RSS on CPU; see [`docs/deployment_validation.md`](docs/deployment_validation.md)). No concurrent user load testing has been performed.

---

## 15. Citation, Attribution & License

### Dataset & Pretrained Model Attribution
- **CUAD Dataset:** Hendrycks, D., Burns, C., Chen, A., & Ball, S. (2021). *CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review*. NeurIPS 2021 Datasets and Benchmarks Track ([arXiv:2103.06268](https://arxiv.org/abs/2103.06268)). Dataset distributed by **The Atticus Project** under **CC BY 4.0** (Zenodo DOI: [10.5281/zenodo.4595826](https://doi.org/10.5281/zenodo.4595826)).
- **Backbone Model:** Chalkidis, I., Fergadiotis, M., Malakasiotis, P., Aletras, N., & Androutsopoulos, I. (2020). *LEGAL-BERT: The Muppets straight out of Law School*. Findings of EMNLP 2020 (`nlpaueb/legal-bert-base-uncased`).

### Author & License
- **Author:** Aayushi Gupta
- **License:** MIT (declared in `pyproject.toml`)
