"""RiskLoop Portfolio Streamlit Demo Application.

SRD Traceability: Portfolio Interface, FR-14..FR-16, FR-21, FR-22, NFR-06..NFR-08
"""

import sys
import json
import html
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional
import streamlit as st

# Add src/ to sys.path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from riskloop.inference.predictor import RiskLoopPredictor
from riskloop.inference.loader import (
    HF_REPO_ID,
    HF_REVISION,
    ModelLoader,
    REPRESENTATIVE_RUN_MAPPING,
)

# Application input limits (safety limits, not measured model capacity)
MAX_UPLOAD_BYTES = 1 * 1024 * 1024  # 1 MB
MAX_CONTRACT_CHARS = 50_000         # 50,000 characters
_PREDICTION_STATE_KEYS = ("prediction", "analyzed_source", "analyzed_text")

# Page Configuration
st.set_page_config(
    page_title="RiskLoop - AI Contract Risk Extraction",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #1E293B;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #64748B;
        margin-bottom: 1.5rem;
    }
    .card-detected {
        background-color: #F0FDF4;
        border: 1px solid #BBF7D0;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .card-not-detected {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1rem;
        margin-bottom: 1rem;
    }
    .badge-detected {
        background-color: #166534;
        color: #FFFFFF;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.85rem;
    }
    .badge-not-detected {
        background-color: #64748B;
        color: #FFFFFF;
        font-weight: 600;
        padding: 0.2rem 0.6rem;
        border-radius: 4px;
        font-size: 0.85rem;
    }
    .score-label {
        font-size: 0.9rem;
        color: #475569;
        margin-top: 0.5rem;
    }
    .score-val {
        font-size: 1.2rem;
        font-weight: 700;
        color: #0F172A;
    }
    .context-box {
        background-color: #F1F5F9;
        border-left: 4px solid #2563EB;
        padding: 0.8rem 1rem;
        font-family: monospace;
        font-size: 0.9rem;
        border-radius: 4px;
        white-space: pre-wrap;
        word-break: break-word;
    }
    .highlight-span {
        background-color: #FEF08A;
        color: #854D0E;
        font-weight: 600;
        padding: 2px 4px;
        border-radius: 3px;
    }
    .disclaimer-footer {
        font-size: 0.8rem;
        color: #94A3B8;
        text-align: center;
        margin-top: 3rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(
    show_spinner=(
        "Initializing RiskLoop models (first run downloads & SHA-256 verifies "
        "checkpoints from Hugging Face)..."
    )
)
def get_predictor() -> RiskLoopPredictor:
    """Instantiate and cache RiskLoopPredictor resource."""
    return RiskLoopPredictor(pretrained=True)


def decode_uploaded_bytes(raw_bytes: bytes, max_bytes: int = MAX_UPLOAD_BYTES) -> str:
    """Decode uploaded UTF-8 or UTF-8 BOM text bytes within the application upload limit."""
    if len(raw_bytes) > max_bytes:
        limit_mb = max_bytes / (1024 * 1024)
        raise ValueError(
            f"Uploaded file is too large ({len(raw_bytes):,} bytes). "
            f"Application limit is {limit_mb:.0f} MB ({max_bytes:,} bytes); "
            "please upload a shorter .txt contract."
        )
    try:
        return raw_bytes.decode("utf-8-sig")
    except UnicodeDecodeError as exc:
        raise ValueError(
            "Unable to decode uploaded file as UTF-8 text (UTF-8 and UTF-8 BOM are supported). "
            "Please save the contract as a UTF-8 .txt file and try again."
        ) from exc


def validate_contract_text(contract_text: str, max_chars: int = MAX_CONTRACT_CHARS) -> Optional[str]:
    """Validate contract text before inference; return actionable error string or None."""
    if not contract_text or not contract_text.strip():
        return "Please select or enter non-empty contract text before running analysis."
    if len(contract_text) > max_chars:
        return (
            f"Contract text exceeds the application limit of {max_chars:,} characters "
            f"(got {len(contract_text):,} characters). This is an application safety limit, "
            "not a measured model capacity. Please shorten the input and try again."
        )
    return None


def clear_prediction_state(session_state: MutableMapping[str, Any]) -> None:
    """Clear stored prediction results and analyzed input metadata (preserves cached predictor)."""
    for key in _PREDICTION_STATE_KEYS:
        session_state.pop(key, None)


def should_clear_stale_prediction(
    session_state: Mapping[str, Any],
    current_source: str,
    current_text: str,
) -> bool:
    """Return True if stored prediction no longer matches the active input source or text."""
    if "prediction" not in session_state:
        return False
    return (
        session_state.get("analyzed_source") != current_source
        or session_state.get("analyzed_text") != current_text
    )


def format_evidence_context_html(
    orig_text: str,
    char_start: int,
    char_end: int,
    context_chars: int = 200,
    expected_text: Optional[str] = None,
) -> Optional[str]:
    """Build HTML-escaped surrounding context snippet with highlighted evidence span.

    Returns None if offsets are out of bounds, invalid, or do not match expected_text.
    """
    if (
        not isinstance(orig_text, str)
        or not isinstance(char_start, int)
        or not isinstance(char_end, int)
        or char_start < 0
        or char_end <= char_start
        or char_end > len(orig_text)
    ):
        return None
    if expected_text is not None and orig_text[char_start:char_end] != expected_text:
        return None
    ctx_start = max(0, char_start - context_chars)
    ctx_end = min(len(orig_text), char_end + context_chars)
    before_text = html.escape(orig_text[ctx_start:char_start])
    evidence_text = html.escape(orig_text[char_start:char_end])
    after_text = html.escape(orig_text[char_end:ctx_end])
    return (
        f'<div class="context-box">'
        f'{before_text}'
        f'<span class="highlight-span">{evidence_text}</span>'
        f'{after_text}'
        f'</div>'
    )


def load_sample_contract(filename: str) -> str:
    """Load text content of a sample contract file."""
    sample_path = Path(__file__).parent / "examples" / filename
    if sample_path.exists():
        with open(sample_path, "r", encoding="utf-8") as f:
            return f.read()
    return ""


def _load_json_artifact(rel_path: str) -> dict:
    """Load a repository JSON artifact if present, returning {} on absence."""
    artifact_path = Path(__file__).parent / rel_path
    if artifact_path.exists():
        with open(artifact_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return {}


def main():
    # Header Section
    st.markdown('<div class="main-header">⚖️ RiskLoop: Contract Risk Extraction</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="sub-header">Analyze legal contracts for target risk clauses using Legal-BERT Condition A single-task models.</div>',
        unsafe_allow_html=True
    )

    loader_check = ModelLoader(base_dir=Path(__file__).parent)
    missing_ckpts = [
        t for t in REPRESENTATIVE_RUN_MAPPING
        if loader_check.resolve_checkpoint_path(t, allow_remote=False) is None
    ]
    if missing_ckpts:
        st.info(
            "One or more representative checkpoints are not present locally "
            f"({', '.join(missing_ckpts)}). When you run analysis, they will be lazily downloaded "
            f"from Hugging Face (`{HF_REPO_ID}` @ `{HF_REVISION[:7]}`) and SHA-256 verified before loading."
        )

    # Sidebar Options
    st.sidebar.header("Input Contract Options")
    input_method = st.sidebar.radio(
        "Choose Input Method",
        ["Sample Contract", "Upload .txt File", "Paste Text"],
        index=0
    )

    contract_text = ""
    source_name = "Custom Input"
    input_error: Optional[str] = None

    if input_method == "Sample Contract":
        sample_choice = st.sidebar.selectbox(
            "Select Sample Contract",
            ["NDA Demo (Non-Disclosure Agreement)", "Services Agreement Demo (Master Services)"]
        )
        if "NDA Demo" in sample_choice:
            contract_text = load_sample_contract("sample_contract_nda.txt")
            source_name = "Sample NDA Demo"
        else:
            contract_text = load_sample_contract("sample_contract_services.txt")
            source_name = "Sample Services Agreement Demo"

    elif input_method == "Upload .txt File":
        uploaded_file = st.sidebar.file_uploader("Upload Contract Text File", type=["txt"])
        if uploaded_file is not None:
            try:
                contract_text = decode_uploaded_bytes(uploaded_file.read(), max_bytes=MAX_UPLOAD_BYTES)
                source_name = uploaded_file.name
            except ValueError as exc:
                input_error = str(exc)
                source_name = uploaded_file.name
                st.error(input_error)

    elif input_method == "Paste Text":
        contract_text = st.sidebar.text_area("Paste Contract Text Here", height=250)
        source_name = "Pasted Contract Text"

    # Clear stale predictions whenever active input source/text changes or upload fails
    if input_error or should_clear_stale_prediction(st.session_state, source_name, contract_text):
        clear_prediction_state(st.session_state)

    # Contract Text Preview Section
    with st.expander("📄 View Input Contract Text", expanded=(input_method != "Sample Contract")):
        if contract_text.strip():
            st.text_area("Contract Content", contract_text, height=200, disabled=True)
            st.caption(
                f"Length: {len(contract_text):,} / {MAX_CONTRACT_CHARS:,} characters "
                "(application limit; max .txt upload 1 MB)"
            )
            if len(contract_text) > MAX_CONTRACT_CHARS:
                st.error(validate_contract_text(contract_text, max_chars=MAX_CONTRACT_CHARS))
        else:
            st.info("No contract text loaded yet. Please select a sample contract, upload a .txt file, or paste contract text.")

    # Action Button
    analyze_clicked = st.button("🔍 Analyze Contract", type="primary", use_container_width=True)

    # Maintain prediction in session state
    if analyze_clicked:
        clear_prediction_state(st.session_state)
        validation_error = input_error or validate_contract_text(contract_text, max_chars=MAX_CONTRACT_CHARS)
        if validation_error:
            st.error(validation_error)
            return

        try:
            with st.spinner(
                "Executing 512-token sliding window inference "
                "(first run lazily downloads & SHA-256 verifies Hugging Face checkpoints)..."
            ):
                predictor = get_predictor()
                st.session_state["prediction"] = predictor.predict(contract_text)
                st.session_state["analyzed_source"] = source_name
                st.session_state["analyzed_text"] = contract_text
        except (FileNotFoundError, RuntimeError, ValueError) as e:
            clear_prediction_state(st.session_state)
            st.error(f"Model loading or inference failed: {str(e)}")
            return
        except Exception as e:
            clear_prediction_state(st.session_state)
            st.error(f"Inference Exception: {str(e)}")
            st.exception(e)
            return

    # Render Prediction Results
    if "prediction" in st.session_state:
        pred = st.session_state["prediction"]
        orig_text = st.session_state["analyzed_text"]
        analyzed_name = st.session_state["analyzed_source"]

        st.markdown("---")
        st.subheader("📊 Analysis Summary")

        tasks = pred["tasks"]
        detected_count = sum(1 for t in tasks.values() if t["detected"])

        col1, col2, col3, col4 = st.columns(4)
        col1.metric("Contract Analyzed", analyzed_name)
        col2.metric("Length", f"{pred['contract_length_chars']:,} chars")
        col3.metric("Chunks Processed", pred["num_chunks"])
        col4.metric("Target Clauses Detected", f"{detected_count} / {len(tasks)}")

        st.caption("ℹ️ *Model score is an uncalibrated logit-based detection score; it is not a probability.*")

        st.markdown("### 🎯 Risk Clause Detection Results")

        cards_cols = st.columns(3)
        for idx, (task_name, task_data) in enumerate(tasks.items()):
            with cards_cols[idx]:
                st.markdown(f"#### {task_name}")

                if task_data["detected"]:
                    st.markdown('<span class="badge-detected">DETECTED</span>', unsafe_allow_html=True)
                else:
                    st.markdown('<span class="badge-not-detected">NOT DETECTED</span>', unsafe_allow_html=True)

                st.markdown(f'<div class="score-label">Model Score</div>', unsafe_allow_html=True)
                st.markdown(f'<div class="score-val">{task_data["model_score"]:+.6f}</div>', unsafe_allow_html=True)

                st.caption(f"Representative: **{task_data['model']}** (Seed {task_data['seed']})")

                if task_data["detected"] and task_data["character_start"] is not None:
                    c_s = task_data["character_start"]
                    c_e = task_data["character_end"]
                    st.caption(f"Character Offsets: `[{c_s} .. {c_e}]`")
                    st.markdown("**Evidence Snippet:**")
                    st.info(f'"{task_data["predicted_text"]}"')
                else:
                    st.caption("Evidence: *Unavailable / None*")

        # Evidence & Document Context Viewer
        st.markdown("---")
        st.markdown("### 🔍 Detected Clause Evidence & Document Context")

        has_any_detected = any(t["detected"] for t in tasks.values())
        if not has_any_detected:
            st.info("No target risk clauses were detected in this document.")
        else:
            for task_name, task_data in tasks.items():
                if task_data["detected"]:
                    with st.expander(f"📍 Clause: {task_name}", expanded=True):
                        c_s = task_data["character_start"]
                        c_e = task_data["character_end"]
                        evidence = task_data["predicted_text"]

                        if c_s is not None and c_e is not None and evidence:
                            formatted_html = format_evidence_context_html(
                                orig_text,
                                c_s,
                                c_e,
                                context_chars=200,
                                expected_text=evidence,
                            )
                            if formatted_html is None:
                                st.warning(
                                    "Evidence text and character offsets are inconsistent; "
                                    "highlighted context was not rendered."
                                )
                            else:
                                st.markdown("**Extracted Evidence Text:**")
                                st.write(f"> *\"{evidence}\"*")
                                st.caption(f"Character offsets: `[{c_s} .. {c_e}]` | Length: {c_e - c_s} chars")

                                st.markdown("**Surrounding Document Context:**")
                                st.markdown(formatted_html, unsafe_allow_html=True)
                        else:
                            st.warning("Evidence text marked detected, but offset boundaries were unavailable.")

    # Technical Details Section
    with st.expander("🛠️ Technical Architecture & Pipeline Details", expanded=False):
        st.markdown("""
        **System Architecture:**
        - **Model Backbone:** `nlpaueb/legal-bert-base-uncased` (`109,483,778` parameters per `SingleTaskModel`)
        - **Inference Pipeline:** 512-token sliding window chunking with 256-token stride
        - **Offset Mapping:** Character-level span resolution via Hugging Face `return_offsets_mapping=True`
        - **Target Tasks & Representative Models:**
          - **Cap On Liability:** `run_03` (Seed 44)
          - **Anti-Assignment:** `run_04` (Seed 42)
          - **Termination For Convenience:** `run_07` (Seed 42)
        - **Logit Decoding:** Standardized $S_{\\text{span}} - S_{\\text{no\\_answer}}$ logit difference over valid document text tokens.
        """)

    # Verified Phase 5C Validation Results & Phase 6 Provenance Status
    with st.expander("📊 Verified Phase 5C Validation Results & Phase 6 Provenance", expanded=False):
        decision_data = _load_json_artifact("reports/experiments/decision_analysis.json")
        provenance_data = _load_json_artifact("reports/experiments/phase6_provenance.json")

        st.markdown("#### Phase 5C Validation Decision Results (`reports/experiments/decision_analysis.json`)")
        if decision_data and "stage1_descriptive_statistics" in decision_data:
            st.markdown(
                "Evaluated strictly on the locked validation split (`76` contracts / `3,193` chunks; "
                "primary metric: chunk-level `class_1_f1`). Joint multi-task Condition B triggered the "
                "Stage 2B global regression veto (`joint_architecture_vetoed: true`), so all tasks adopted Condition A."
            )
            stats = decision_data["stage1_descriptive_statistics"]
            reps = decision_data.get("representative_models", {})
            adoptions = decision_data.get("final_task_adoptions", {})

            val_rows = []
            for task_name in ["Cap On Liability", "Anti-Assignment", "Termination For Convenience"]:
                cond_a = stats.get(task_name, {}).get("Condition_A", {})
                cond_b = stats.get(task_name, {}).get("Condition_B", {})
                rep = reps.get(task_name, {})
                val_rows.append({
                    "Task": task_name,
                    "Cond A Median Val F1": f"{cond_a.get('median', 0.0):.6f}",
                    "Cond B Median Val F1": f"{cond_b.get('median', 0.0):.6f}",
                    "Adopted": adoptions.get(task_name, "—"),
                    "Representative Model": f"{rep.get('run_name', '—')} (Seed {rep.get('seed', '—')})"
                })
            st.table(val_rows)
        else:
            st.info("Phase 5C decision artifact (`reports/experiments/decision_analysis.json`) is not available.")

        st.markdown("#### Phase 6 Held-Out Test Evaluation Status (`reports/experiments/phase6_provenance.md`)")
        ckpt_status = provenance_data.get("original_checkpoint_status", {}).get("status", "UNAVAILABLE")
        st.warning(
            f"**Phase 6 Test Metrics Unavailable (`{ckpt_status}`):** No persisted Phase 6 test-evaluation "
            "results artifact exists in this repository. The locked test split (`data/splits/contract_split_map.json`) "
            "contains **77 held-out contracts** (`3,178` chunks), and original representative Phase 5B checkpoints "
            "(`run_03`, `run_04`, `run_07`) were not persisted from ephemeral Kaggle container storage. "
            f"Verified protocol-faithful reproduced checkpoints are hosted on Hugging Face (`{HF_REPO_ID}` @ `{HF_REVISION[:7]}`) "
            "for inference; see `docs/phase6_recovery_audit.md`."
        )

    # Disclaimer Footer
    st.markdown(
        '<div class="disclaimer-footer">'
        'RiskLoop is a portfolio ML project demonstrating contract clause detection using Legal-BERT. '
        'Results are model predictions and are not legal advice.'
        '</div>',
        unsafe_allow_html=True
    )


if __name__ == "__main__":
    main()
