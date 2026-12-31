# RiskLoop Phase 6 Provenance & Recovery Audit Closure

**Status:** Closed (read-only audit complete; no Phase 6 test-evaluation artifact recovered)
**Baseline Commit:** `4000346a8e24bef23c390f1da0b39d81502ab94c`
**Related Records:** [`reports/experiments/phase6_provenance.json`](../reports/experiments/phase6_provenance.json) | [`reports/experiments/phase6_provenance.md`](../reports/experiments/phase6_provenance.md) | [`reports/experiments/decision_analysis.json`](../reports/experiments/decision_analysis.json) | [`docs/deployment_validation.md`](deployment_validation.md)

---

## 1. Original Phase 6 Evaluation Infrastructure & Six Preflight Gates

The locked Phase 6 evaluation path is implemented in `src/riskloop/evaluation/test_evaluator.py` (`TestSetEvaluator`, `validate_phase6_preflight`) and `scripts/run_phase6_test_evaluation.py`.

Before accessing `data/processed/test_chunks.json` (recorded SHA-256: `44c42d672685d1851efe33e5aecb6f603e1c2e1446b99bc33e985fc64d56d185`), `validate_phase6_preflight` enforces **six hard-fail preflight gates**:

1. `decision_analysis.json` exists and is valid (non-empty).
2. `joint_architecture_vetoed == true` (FR-32).
3. Evaluation threshold is locked to exactly `0.0` (binarizing logit deltas `model_score >= 0.0`).
4. Representative model selections match the frozen mapping:
   - **Cap On Liability:** `Condition_A`, `run_03`, Seed `44`
   - **Anti-Assignment:** `Condition_A`, `run_04`, Seed `42`
   - **Termination For Convenience:** `Condition_A`, `run_07`, Seed `42`
5. Checkpoint files exist at target paths (`reports/experiments/run_XX/best_model.pt`).
6. No Phase 6 evaluation output artifact already exists (enforcing single-pass execution, FR-39/FR-40).

---

## 2. Frozen Condition A Architecture & Representative Model Selection

In Phase 5C validation decision analysis (`reports/experiments/decision_analysis.json`, evaluated strictly on the `3,193` validation chunks with test-set isolation enforced):

- **Joint Multi-Task Veto:** Condition B triggered the Stage 2B global regression veto across all three tasks (`joint_architecture_vetoed: true`):
  - **Anti-Assignment:** median regression `0.0561 > 0.005`, `2/3` Condition B runs `< min(A) (0.7413)`
  - **Cap On Liability:** median regression `0.0843 > 0.005`, `3/3` Condition B runs `< min(A) (0.7819)`
  - **Termination For Convenience:** median regression `0.0828 > 0.005`, `3/3` Condition B runs `< min(A) (0.6241)`
- **Final Task Adoptions:** All three tasks adopted **Condition A** (`SingleTaskModel`, `nlpaueb/legal-bert-base-uncased` encoder + `nn.Linear(768, 2)` head, `109,483,778` parameters per model).
- **Selected Representative Runs:** Median validation seed per task (`run_03` seed `44`, `run_04` seed `42`, `run_07` seed `42`).

---

## 3. Original Historical Checkpoints (Unavailable)

As recorded in `reports/experiments/phase6_provenance.json` (`commit_head: 19cfaf21dddc0013296a56366e2bbcdb3cc60b4e`):

- **Availability Status:** `UNAVAILABLE`
- **Reason:** The original Phase 5B representative binaries (`run_03`, `run_04`, `run_07`) were written to ephemeral container storage (`/kaggle/working/RiskLoop/reports/experiments/run_XX/`) and were not persisted to Git or an external artifact store.
- **Implication:** Byte-for-byte or weight-for-weight reproduction of any historical Phase 6 test inference run using those original binaries is not possible.

---

## 4. Available Protocol-Faithful Reproduced Checkpoints (Verified & Hosted)

Separate **protocol-faithful reproduced checkpoints** (`PROTOCOL_FAITHFUL_REPRODUCTION`) were recovered from Kaggle datasets (`aayuwu18/riskloop-run03-checkpoint-v1`, `aayuwu18/riskloop-run04-checkpoint-v1`, `aayuwu18/riskloop-run07-checkpoint-v1`), verified locally outside Git, and uploaded to Hugging Face Hub at a pinned revision:

- **Repository:** `aayushiii18/riskloop-representative-checkpoints`
- **Pinned Revision:** `def64f6384ce366b08c6b318dcf149837cb30abb`

| Task | Run / Seed | Remote Filename | Size (bytes) | Verified SHA-256 |
| :--- | :--- | :--- | ---: | :--- |
| **Cap On Liability** | `run_03` / `44` | `run_03_best_model.pt` | `438001498` | `8689ef00a0718713f4ae8bdf8b48d3441b5d9a2ccd13ae322185862551c6f674` |
| **Anti-Assignment** | `run_04` / `42` | `run_04_best_model.pt` | `438001498` | `ea6a75254798342e0cc3925dd8adca1ba9b5bb60c6a631ddf14057748c01947c` |
| **Termination For Convenience** | `run_07` / `42` | `run_07_best_model.pt` | `438001498` | `a8a28902ef3dbc28e706135e8599f01cfa8c0e9c4c05cc081818e3027deda119` |

All three checkpoints are verified Legal-BERT `SingleTaskModel` state dicts (`201` keys each) and load cleanly via `torch.load(..., map_location="cpu", weights_only=True)` and `model.load_state_dict(..., strict=True)`.

---

## 5. Recovery Audit Scope & Missing Final Test Evaluation Artifacts

A read-only recovery audit inspected:

1. **Local repository directories:** `reports/experiments/` (`decision_analysis.json`, `phase6_provenance.json`, `phase6_provenance.md`) and `reports/reproductions/` (empty).
2. **External local checkpoint directory (`C:\Users\aayushi\RiskLoop-checkpoints\`):** contained the three reproduced `.pt` binaries, their three training validation JSONs (`run_03_result.json`, `run_04_result.json`, `run_07_result.json`), the HF model card `README.md`, `riskloop_cloud_validation.json`, and the Phase D.4 Git patch.
3. **Three Kaggle checkpoint datasets / notebooks & historical conversation records:** confirmed the reproduced training checkpoints and validation logs, but did not yield a persisted `phase6_test_evaluation.json` or test-set evaluation log.

**Finding:** **No persisted Phase 6 final test-evaluation artifact (`phase6_test_evaluation.json` or equivalent log) was found** in any inspected location.

---

## 6. Evidence Categories (Strictly Distinguished)

These three categories of numbers come from different runs/splits and **must not** be conflated:

| Category | Source | Split / Input | Key Values |
| :--- | :--- | :--- | :--- |
| **Historical Phase 5C Validation** | `reports/experiments/decision_analysis.json`, `phase6_provenance.json` | Validation (`data/processed/val_chunks.json`, `3,193` chunks) | `run_03` F1 `0.791837` (ep 3); `run_04` F1 `0.771831` (ep 2); `run_07` F1 `0.666667` (ep 2) |
| **Reproduced Phase 5B Validation** | Local `run_XX_result.json` (outside Git, accompanying HF checkpoints) | Validation (`data/processed/val_chunks.json`, `3,193` chunks) | `run_03` F1 `0.795181`, ROC-AUC `0.981057`, PR-AUC `0.891366` (ep 4); `run_04` F1 `0.793939`, ROC-AUC `0.973163`, PR-AUC `0.890385` (ep 1); `run_07` F1 `0.666667`, ROC-AUC `0.985214`, PR-AUC `0.753472` (ep 4) |
| **Deployment / Inference Benchmark** | `reports/deployment/riskloop_cloud_validation.json`, `docs/deployment_validation.md` | Single `621`-char synthetic contract (`1` chunk) | Cold CLI `48.49s` (`2.23 GiB` RSS); offline CLI `26.85s` (`2.14 GiB` RSS); warm mean `2.96s`; UI/CLI identical |
| **Final Phase 6 Held-Out Test** | **MISSING** | Test (`data/processed/test_chunks.json`, `3,178` chunks / `77` contracts) | **Not persisted — omitted from README and Streamlit UI** |

---

## 7. Unverified Relationship to Historical Test Metrics

- Any previously mentioned Phase 6 test-set metric numbers cannot be verified against a committed or locally recovered evaluation artifact in this repository.
- Furthermore, because the original historical Phase 5B checkpoints are `UNAVAILABLE`, any historical test numbers **cannot** be attributed to the currently hosted protocol-faithful reproduced checkpoints (`aayushiii18/riskloop-representative-checkpoints` @ `def64f6384ce366b08c6b318dcf149837cb30abb`).
- Until a separate, explicitly documented reproduction Phase 6 evaluation is run and persisted with full provenance, RiskLoop publishes **only** verified Phase 5C validation decision results, verified checkpoint hashes, and measured deployment/inference benchmarks.
