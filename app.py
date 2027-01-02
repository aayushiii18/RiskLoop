"""RiskLoop Portfolio Streamlit Demo Application.

SRD Traceability: Portfolio Interface, FR-14..FR-16, FR-21, FR-22, NFR-06..NFR-08
"""

import html
import json
import re
import sys
from pathlib import Path
from typing import Any, Mapping, MutableMapping, Optional

import streamlit as st

# Add src/ to sys.path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from riskloop.inference.loader import (
    HF_REPO_ID,
    HF_REVISION,
    ModelLoader,
    REPRESENTATIVE_RUN_MAPPING,
)
from riskloop.inference.predictor import RiskLoopPredictor

# Application input limits (safety limits, not measured model capacity)
MAX_UPLOAD_BYTES = 1 * 1024 * 1024  # 1 MB
MAX_CONTRACT_CHARS = 50_000         # 50,000 characters
_PREDICTION_STATE_KEYS = ("prediction", "analyzed_source", "analyzed_text")

_TASK_DESCRIPTIONS = {
    "Cap On Liability": "Caps or limits aggregate financial exposure under the agreement.",
    "Anti-Assignment": "Restricts transfer or assignment of rights without consent.",
    "Termination For Convenience": "Grants a right to terminate without cause on notice.",
}

# Page Configuration
st.set_page_config(
    page_title="RiskLoop | Contract Clause Detection",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Enterprise Legal-Tech Stylesheet
# Palette: Navy #0F172A | Slate #334155 | Teal #0D9488 | Canvas #F8FAFC | Surface #FFFFFF
_CUSTOM_CSS = """
<style>
    /* Global layout & typography */
    .stApp {
        background-color: #F8FAFC;
        color: #0F172A;
    }
    .block-container {
        padding-top: 2rem;
        padding-bottom: 2.5rem;
        max-width: 1200px;
    }

    /* High-contrast read-only contract preview */
    textarea:disabled,
    div[data-testid="stTextArea"] textarea:disabled {
        color: #0F172A !important;
        -webkit-text-fill-color: #0F172A !important;
        background-color: #FFFFFF !important;
        opacity: 1 !important;
        border: 1px solid #CBD5E1 !important;
    }

    /* Sidebar polish */
    section[data-testid="stSidebar"] {
        background-color: #FFFFFF;
        border-right: 1px solid #E2E8F0;
    }
    .sidebar-brand {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.09em;
        text-transform: uppercase;
        color: #0D9488;
        margin-bottom: 0.25rem;
    }
    .sidebar-title {
        font-size: 1.1rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.75rem 0;
    }
    .sidebar-note {
        font-size: 0.8rem;
        line-height: 1.45;
        color: #475569;
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 0.65rem 0.75rem;
        margin-top: 0.75rem;
    }

    /* Primary application header */
    .rl-header {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0D9488;
        border-radius: 8px;
        padding: 1.35rem 1.6rem;
        margin-bottom: 1.1rem;
    }
    .rl-eyebrow {
        font-size: 0.72rem;
        font-weight: 700;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #0D9488;
        margin-bottom: 0.35rem;
    }
    .rl-title {
        font-size: 1.85rem;
        font-weight: 700;
        letter-spacing: -0.02em;
        color: #0F172A;
        line-height: 1.2;
        margin: 0 0 0.4rem 0;
    }
    .rl-subtitle {
        font-size: 0.96rem;
        color: #334155;
        line-height: 1.5;
        margin: 0 0 0.7rem 0;
    }
    .rl-meta {
        font-size: 0.8rem;
        color: #475569;
        margin: 0;
    }
    .rl-meta code {
        background-color: #F1F5F9;
        color: #0F172A;
        padding: 0.1rem 0.35rem;
        border-radius: 4px;
        font-size: 0.76rem;
    }

    /* Section labels */
    .rl-section-title {
        font-size: 1.08rem;
        font-weight: 700;
        color: #0F172A;
        margin: 1.25rem 0 0.25rem 0;
        letter-spacing: -0.01em;
    }
    .rl-section-sub {
        font-size: 0.84rem;
        color: #475569;
        margin: 0 0 0.85rem 0;
    }

    /* Empty state card */
    .rl-empty-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 1.4rem 1.6rem;
        margin: 1.1rem 0 1.25rem 0;
    }
    .rl-empty-heading {
        font-size: 1rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0 0 0.35rem 0;
    }
    .rl-empty-copy {
        font-size: 0.88rem;
        color: #475569;
        margin: 0 0 1rem 0;
        line-height: 1.5;
    }
    .rl-step-grid {
        display: grid;
        grid-template-columns: repeat(3, minmax(0, 1fr));
        gap: 0.85rem;
    }
    .rl-step {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-radius: 6px;
        padding: 0.85rem 0.95rem;
    }
    .rl-step-num {
        font-size: 0.7rem;
        font-weight: 700;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #0D9488;
        margin-bottom: 0.2rem;
    }
    .rl-step-title {
        font-size: 0.88rem;
        font-weight: 600;
        color: #0F172A;
        margin-bottom: 0.2rem;
    }
    .rl-step-desc {
        font-size: 0.8rem;
        color: #475569;
        line-height: 1.4;
    }

    /* Summary KPI cards */
    .rl-metric-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 8px;
        padding: 0.9rem 1rem;
        min-height: 82px;
    }
    .rl-metric-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.06em;
        text-transform: uppercase;
        color: #475569;
        margin-bottom: 0.35rem;
    }
    .rl-metric-value {
        font-size: 1.25rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.25;
        word-break: break-word;
    }
    .rl-metric-value-sm {
        font-size: 0.98rem;
        font-weight: 600;
        color: #0F172A;
        line-height: 1.3;
        word-break: break-word;
    }

    /* Clause detection cards */
    .card-detected {
        background-color: #FFFFFF;
        border: 1px solid #CCFBF1;
        border-top: 3px solid #0D9488;
        border-radius: 8px;
        padding: 1.1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .card-not-detected {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-top: 3px solid #CBD5E1;
        border-radius: 8px;
        padding: 1.1rem 1.15rem;
        margin-bottom: 0.85rem;
    }
    .card-header-row {
        display: flex;
        align-items: flex-start;
        justify-content: space-between;
        gap: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .card-title {
        font-size: 0.98rem;
        font-weight: 700;
        color: #0F172A;
        line-height: 1.3;
        margin: 0;
    }
    .badge-detected {
        display: inline-block;
        background-color: #F0FDFA;
        color: #0F766E;
        border: 1px solid #5EEAD4;
        font-weight: 700;
        letter-spacing: 0.05em;
        padding: 0.16rem 0.5rem;
        border-radius: 4px;
        font-size: 0.68rem;
        white-space: nowrap;
    }
    .badge-not-detected {
        display: inline-block;
        background-color: #F1F5F9;
        color: #334155;
        border: 1px solid #CBD5E1;
        font-weight: 700;
        letter-spacing: 0.05em;
        padding: 0.16rem 0.5rem;
        border-radius: 4px;
        font-size: 0.68rem;
        white-space: nowrap;
    }
    .score-label {
        font-size: 0.72rem;
        font-weight: 600;
        letter-spacing: 0.05em;
        text-transform: uppercase;
        color: #475569;
        margin-top: 0.25rem;
    }
    .score-val {
        font-size: 1.35rem;
        font-weight: 700;
        font-variant-numeric: tabular-nums;
        color: #0F172A;
        margin: 0.1rem 0 0.45rem 0;
    }
    .card-meta {
        font-size: 0.78rem;
        color: #475569;
        border-top: 1px solid #F1F5F9;
        padding-top: 0.55rem;
        margin-top: 0.4rem;
        line-height: 1.45;
    }
    .card-snippet {
        font-size: 0.82rem;
        line-height: 1.48;
        color: #1E293B;
        background-color: #F8FAFC;
        border-left: 3px solid #0D9488;
        border-radius: 0 4px 4px 0;
        padding: 0.55rem 0.7rem;
        margin-top: 0.6rem;
        white-space: pre-wrap;
        word-break: break-word;
    }
    .card-empty-evidence {
        font-size: 0.8rem;
        color: #64748B;
        margin-top: 0.6rem;
        font-style: italic;
    }

    /* Evidence & context viewer */
    .evidence-quote {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 3px solid #0F172A;
        border-radius: 0 6px 6px 0;
        padding: 0.75rem 0.95rem;
        font-size: 0.88rem;
        line-height: 1.55;
        color: #0F172A;
        white-space: pre-wrap;
        word-break: break-word;
        margin: 0.35rem 0 0.55rem 0;
    }
    .context-box {
        background-color: #F8FAFC;
        border: 1px solid #E2E8F0;
        border-left: 4px solid #0D9488;
        padding: 0.95rem 1.05rem;
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.84rem;
        line-height: 1.6;
        color: #334155;
        border-radius: 0 6px 6px 0;
        white-space: pre-wrap;
        word-break: break-word;
    }
    .highlight-span {
        background-color: #CCFBF1;
        color: #0F172A;
        border: 1px solid #5EEAD4;
        font-weight: 600;
        padding: 1px 4px;
        border-radius: 3px;
    }

    /* Primary button refinement */
    div.stButton > button[kind="primary"] {
        background-color: #0F172A;
        border: 1px solid #0F172A;
        color: #FFFFFF;
        font-weight: 600;
        border-radius: 6px;
        padding: 0.6rem 1.2rem;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #0D9488;
        border-color: #0D9488;
        color: #FFFFFF;
    }

    /* Download button refinement */
    div.stDownloadButton > button {
        background-color: #FFFFFF;
        border: 1px solid #CBD5E1;
        color: #0F172A;
        font-weight: 600;
        border-radius: 6px;
    }
    div.stDownloadButton > button:hover {
        border-color: #0D9488;
        color: #0F766E;
    }

    /* Footer */
    .disclaimer-footer {
        font-size: 0.78rem;
        line-height: 1.5;
        color: #475569;
        text-align: center;
        margin-top: 2.5rem;
        padding-top: 1rem;
        border-top: 1px solid #E2E8F0;
    }

    /* Responsive adjustments */
    @media (max-width: 900px) {
        .rl-step-grid {
            grid-template-columns: 1fr;
        }
        .rl-title {
            font-size: 1.5rem;
        }
    }
</style>
"""


def _inject_custom_css() -> None:
    """Inject custom CSS on every Streamlit rerun so styles persist across interactions."""
    st.markdown(_CUSTOM_CSS, unsafe_allow_html=True)


def _escape_with_line_breaks(text: str) -> str:
    """Escape HTML first, then convert line breaks to <br> so Markdown never parses lists."""
    escaped = html.escape(text)
    return escaped.replace("\r\n", "\n").replace("\r", "\n").replace("\n", "<br>")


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


def _is_valid_evidence_span(
    orig_text: str,
    char_start: Any,
    char_end: Any,
    expected_text: Optional[str] = None,
) -> bool:
    """Return True iff offsets are valid in-bounds ints and match expected_text verbatim."""
    if (
        not isinstance(orig_text, str)
        or not isinstance(char_start, int)
        or isinstance(char_start, bool)
        or not isinstance(char_end, int)
        or isinstance(char_end, bool)
        or char_start < 0
        or char_end <= char_start
        or char_end > len(orig_text)
    ):
        return False
    if expected_text is not None:
        return isinstance(expected_text, str) and orig_text[char_start:char_end] == expected_text
    return True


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
    if not _is_valid_evidence_span(orig_text, char_start, char_end, expected_text=expected_text):
        return None
    ctx_start = max(0, char_start - context_chars)
    ctx_end = min(len(orig_text), char_end + context_chars)
    prefix = "&hellip; " if ctx_start > 0 else ""
    suffix = " &hellip;" if ctx_end < len(orig_text) else ""
    before_text = _escape_with_line_breaks(orig_text[ctx_start:char_start])
    evidence_text = _escape_with_line_breaks(orig_text[char_start:char_end])
    after_text = _escape_with_line_breaks(orig_text[char_end:ctx_end])
    return (
        f'<div class="context-box">'
        f"{prefix}{before_text}"
        f'<span class="highlight-span">{evidence_text}</span>'
        f"{after_text}{suffix}"
        f"</div>"
    )


def build_export_filename(source_name: str) -> str:
    """Build a safe deterministic JSON filename from the analyzed contract source name."""
    stem = Path(source_name or "contract").stem
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", stem).strip("_").lower()
    if not cleaned:
        cleaned = "contract"
    return f"{cleaned}_riskloop_results.json"


def serialize_prediction_json(prediction: Mapping[str, Any]) -> str:
    """Serialize the prediction dictionary to formatted UTF-8 JSON without modifying schema."""
    return json.dumps(dict(prediction), indent=2, ensure_ascii=False)


def render_task_card_html(
    task_name: str,
    task_data: Mapping[str, Any],
    orig_text: Optional[str] = None,
) -> str:
    """Render an escaped HTML card summarizing a single task's detection outcome."""
    detected = bool(task_data.get("detected"))
    card_cls = "card-detected" if detected else "card-not-detected"
    badge_cls = "badge-detected" if detected else "badge-not-detected"
    badge_text = "DETECTED" if detected else "NOT DETECTED"

    safe_task = html.escape(task_name)
    safe_model = html.escape(str(task_data.get("model", "—")))
    safe_seed = html.escape(str(task_data.get("seed", "—")))
    score_val = float(task_data.get("model_score", 0.0))

    c_s = task_data.get("character_start")
    c_e = task_data.get("character_end")
    evidence = task_data.get("predicted_text")

    offset_line = ""
    if detected:
        if c_s is None or c_e is None or not evidence:
            evidence_html = (
                '<div class="card-empty-evidence">'
                "Warning: Evidence boundaries unavailable; snippet suppressed."
                "</div>"
            )
        elif orig_text is not None and not _is_valid_evidence_span(
            orig_text, c_s, c_e, expected_text=evidence
        ):
            evidence_html = (
                '<div class="card-empty-evidence">'
                "Warning: Evidence text and character offsets are inconsistent; snippet suppressed."
                "</div>"
            )
        else:
            offset_line = f"<br>Offsets: <code>[{html.escape(str(c_s))} .. {html.escape(str(c_e))}]</code>"
            preview = evidence if len(evidence) <= 220 else evidence[:217].rstrip() + "..."
            evidence_html = f'<div class="card-snippet">{_escape_with_line_breaks(preview)}</div>'
    else:
        evidence_html = '<div class="card-empty-evidence">No supporting span extracted.</div>'

    return (
        f'<div class="{card_cls}">'
        f'  <div class="card-header-row">'
        f'    <div class="card-title">{safe_task}</div>'
        f'    <span class="{badge_cls}">{badge_text}</span>'
        f"  </div>"
        f'  <div class="score-label">Uncalibrated Logit Score</div>'
        f'  <div class="score-val">{score_val:+.6f}</div>'
        f'  <div class="card-meta">Model: <strong>{safe_model}</strong> &middot; Seed {safe_seed}{offset_line}</div>'
        f"  {evidence_html}"
        f"</div>"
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


def _render_empty_state() -> None:
    """Render polished initial workspace overview before contract analysis is executed."""
    st.markdown(
        """
<div class="rl-empty-card">
  <div class="rl-empty-heading">Ready to Analyze a Contract</div>
  <div class="rl-empty-copy">
    Select a sample contract, upload a UTF-8 <code>.txt</code> file, or paste text from the sidebar,
    then run <strong>Analyze Contract</strong> to extract target clauses using the three Condition A
    single-task Legal-BERT models.
  </div>
  <div class="rl-step-grid">
    <div class="rl-step">
      <div class="rl-step-num">Step 1</div>
      <div class="rl-step-title">Provide Contract Text</div>
      <div class="rl-step-desc">Use a built-in example, upload a UTF-8 <code>.txt</code> file (&le; 1 MB), or paste text (&le; 50,000 chars).</div>
    </div>
    <div class="rl-step">
      <div class="rl-step-num">Step 2</div>
      <div class="rl-step-title">Run Sliding-Window Inference</div>
      <div class="rl-step-desc">Each model scans 512-token windows with 256-token stride and scores candidate spans against no-answer.</div>
    </div>
    <div class="rl-step">
      <div class="rl-step-num">Step 3</div>
      <div class="rl-step-title">Inspect Evidence &amp; Export</div>
      <div class="rl-step-desc">Review verified character offsets, highlighted document context, and download structured JSON output.</div>
    </div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )

    cols = st.columns(3)
    for idx, (task_name, info) in enumerate(REPRESENTATIVE_RUN_MAPPING.items()):
        desc = html.escape(_TASK_DESCRIPTIONS.get(task_name, ""))
        with cols[idx]:
            st.markdown(
                f'<div class="card-not-detected">'
                f'  <div class="card-title" style="margin-bottom:0.35rem;">{html.escape(task_name)}</div>'
                f'  <div style="font-size:0.82rem;color:#475569;line-height:1.45;min-height:2.5rem;">{desc}</div>'
                f'  <div class="card-meta">Representative: <strong>{html.escape(info["run_name"])}</strong> &middot; Seed {info["seed"]}</div>'
                f"</div>",
                unsafe_allow_html=True,
            )


def _render_prediction_results(pred: Mapping[str, Any], orig_text: str, analyzed_name: str) -> None:
    """Render analysis summary KPIs, JSON export, clause cards, and verified evidence context."""
    tasks = pred["tasks"]
    detected_count = sum(1 for t in tasks.values() if t["detected"])

    header_col, export_col = st.columns([3, 1], vertical_alignment="bottom")
    with header_col:
        st.markdown('<div class="rl-section-title">Analysis Summary</div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="rl-section-sub">'
            "Model score is an uncalibrated logit-based detection score (not a probability or severity rating)."
            "</div>",
            unsafe_allow_html=True,
        )
    with export_col:
        st.download_button(
            label="Download JSON Results",
            data=serialize_prediction_json(pred),
            file_name=build_export_filename(analyzed_name),
            mime="application/json",
            use_container_width=True,
        )

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown(
            f'<div class="rl-metric-card">'
            f'  <div class="rl-metric-label">Contract Analyzed</div>'
            f'  <div class="rl-metric-value-sm">{html.escape(analyzed_name)}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="rl-metric-card">'
            f'  <div class="rl-metric-label">Document Length</div>'
            f'  <div class="rl-metric-value">{pred["contract_length_chars"]:,} chars</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with col3:
        st.markdown(
            f'<div class="rl-metric-card">'
            f'  <div class="rl-metric-label">Chunks Processed</div>'
            f'  <div class="rl-metric-value">{pred["num_chunks"]}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )
    with col4:
        st.markdown(
            f'<div class="rl-metric-card">'
            f'  <div class="rl-metric-label">Clauses Detected</div>'
            f'  <div class="rl-metric-value">{detected_count} / {len(tasks)}</div>'
            f"</div>",
            unsafe_allow_html=True,
        )

    st.markdown('<div class="rl-section-title">Clause Detection Results</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="rl-section-sub">'
        "Binary presence decision uses the locked threshold <code>model_score &gt; 0.0</code> for inference extraction."
        "</div>",
        unsafe_allow_html=True,
    )

    cards_cols = st.columns(3)
    for idx, (task_name, task_data) in enumerate(tasks.items()):
        with cards_cols[idx]:
            st.markdown(render_task_card_html(task_name, task_data, orig_text=orig_text), unsafe_allow_html=True)

    # Evidence & Document Context Viewer
    st.markdown('<div class="rl-section-title">Detected Clause Evidence &amp; Context</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="rl-section-sub">'
        "Highlights are rendered only after verifying that <code>orig_text[start:end]</code> matches the extracted evidence verbatim."
        "</div>",
        unsafe_allow_html=True,
    )

    has_any_detected = any(t["detected"] for t in tasks.values())
    if not has_any_detected:
        st.info("No target risk clauses were detected in this document.")
        return

    for task_name, task_data in tasks.items():
        if not task_data["detected"]:
            continue
        with st.expander(f"Clause Evidence: {task_name}", expanded=True):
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
                    st.caption(
                        f"Extracted Evidence Span | Character offsets: `[{c_s} .. {c_e}]` | "
                        f"Length: {c_e - c_s} chars | Chunk index: {task_data.get('best_chunk_index', '—')}"
                    )
                    st.markdown(
                        f'<div class="evidence-quote">{_escape_with_line_breaks(evidence)}</div>',
                        unsafe_allow_html=True,
                    )
                    st.caption("Surrounding Document Context (up to 200 characters before and after)")
                    st.markdown(formatted_html, unsafe_allow_html=True)
            else:
                st.warning("Evidence text marked detected, but offset boundaries were unavailable.")


def main():
    _inject_custom_css()

    # Header Section
    st.markdown(
        f"""
<div class="rl-header">
  <div class="rl-eyebrow">RiskLoop &middot; Contract Risk Analysis</div>
  <h1 class="rl-title">Contract Clause Detection</h1>
  <p class="rl-subtitle">
    Automated detection and span extraction for key commercial contract clauses using
    Condition A single-task Legal-BERT models.
  </p>
  <p class="rl-meta">
    Backbone: <code>nlpaueb/legal-bert-base-uncased</code> &nbsp;&middot;&nbsp;
    Checkpoints: <code>{html.escape(HF_REPO_ID)}</code> @ <code>{html.escape(HF_REVISION[:7])}</code>
  </p>
</div>
""",
        unsafe_allow_html=True,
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
    st.sidebar.markdown('<div class="sidebar-brand">RiskLoop Workspace</div>', unsafe_allow_html=True)
    st.sidebar.markdown('<div class="sidebar-title">Input Contract</div>', unsafe_allow_html=True)
    input_method = st.sidebar.radio(
        "Input Method",
        ["Sample Contract", "Upload .txt File", "Paste Text"],
        index=0,
    )

    contract_text = ""
    source_name = "Custom Input"
    input_error: Optional[str] = None

    if input_method == "Sample Contract":
        sample_choice = st.sidebar.selectbox(
            "Select Sample Contract",
            ["NDA Demo", "Services Agreement Demo"],
        )
        if sample_choice == "NDA Demo":
            contract_text = load_sample_contract("sample_contract_nda.txt")
            source_name = "Sample NDA Demo"
        else:
            contract_text = load_sample_contract("sample_contract_services.txt")
            source_name = "Sample Services Agreement Demo"

    elif input_method == "Upload .txt File":
        uploaded_file = st.sidebar.file_uploader(
            "Upload Contract (.txt, UTF-8)",
            type=["txt"],
            help="Supports UTF-8 and UTF-8 BOM encoded plain-text files up to 1 MB.",
        )
        if uploaded_file is not None:
            try:
                contract_text = decode_uploaded_bytes(uploaded_file.read(), max_bytes=MAX_UPLOAD_BYTES)
                source_name = uploaded_file.name
            except ValueError as exc:
                input_error = str(exc)
                source_name = uploaded_file.name
                st.error(input_error)

    elif input_method == "Paste Text":
        contract_text = st.sidebar.text_area(
            "Paste Contract Text",
            height=240,
            placeholder="Paste plain-text contract clauses here...",
        )
        source_name = "Pasted Contract Text"

    st.sidebar.markdown(
        f'<div class="sidebar-note">'
        f"<strong>Application Input Limits</strong><br>"
        f"Max upload: 1 MB (<code>.txt</code>, UTF-8 / UTF-8 BOM)<br>"
        f"Max length: {MAX_CONTRACT_CHARS:,} characters<br>"
        f"<span style='color:#64748B;'>Safety limits, not measured model capacity.</span>"
        f"</div>"
        f'<div class="sidebar-note">'
        f"<strong>Public Demo Privacy Notice</strong><br>"
        f"Do not upload confidential, privileged, or personally identifiable documents. "
        f"Use non-confidential or sample contracts only."
        f"</div>",
        unsafe_allow_html=True,
    )

    # Clear stale predictions whenever active input source/text changes or upload fails
    if input_error or should_clear_stale_prediction(st.session_state, source_name, contract_text):
        clear_prediction_state(st.session_state)

    # Contract Text Preview Section
    with st.expander("View Input Contract Text", expanded=(input_method != "Sample Contract")):
        if contract_text.strip():
            st.text_area("Contract Content", contract_text, height=200, disabled=True, label_visibility="collapsed")
            st.caption(
                f"Source: {source_name} | Length: {len(contract_text):,} / {MAX_CONTRACT_CHARS:,} characters "
                "(application limit; max .txt upload 1 MB)"
            )
            if len(contract_text) > MAX_CONTRACT_CHARS:
                st.error(validate_contract_text(contract_text, max_chars=MAX_CONTRACT_CHARS))
        else:
            st.info("No contract text loaded yet. Select a sample contract, upload a .txt file, or paste contract text.")

    # Primary Action Button
    analyze_clicked = st.button("Analyze Contract", type="primary", use_container_width=True)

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

    # Results or Initial Empty State
    if "prediction" in st.session_state:
        _render_prediction_results(
            st.session_state["prediction"],
            st.session_state["analyzed_text"],
            st.session_state["analyzed_source"],
        )
    else:
        _render_empty_state()

    # Secondary Reference Sections
    st.markdown('<div class="rl-section-title" style="margin-top:1.75rem;">Reference &amp; Provenance</div>', unsafe_allow_html=True)

    with st.expander("Technical Architecture & Pipeline Details", expanded=False):
        st.markdown(
            """
        - **Model Backbone:** `nlpaueb/legal-bert-base-uncased` (`109,483,778` parameters per `SingleTaskModel`)
        - **Inference Pipeline:** 512-token sliding window chunking with 256-token stride
        - **Offset Mapping:** Character-level span resolution via Hugging Face `return_offsets_mapping=True`
        - **Target Tasks & Representative Models:**
          - **Cap On Liability:** `run_03` (Condition A, Seed `44`)
          - **Anti-Assignment:** `run_04` (Condition A, Seed `42`)
          - **Termination For Convenience:** `run_07` (Condition A, Seed `42`)
        - **Logit Decoding:** Standardized $S_{\\text{span}} - S_{\\text{no\\_answer}}$ logit difference over valid document text tokens.
        - **Safe Loading:** Pinned Hugging Face revision, byte-size and SHA-256 verification, `torch.load(..., map_location="cpu", weights_only=True)`, and `strict=True` state dict loading.
        """
        )

    with st.expander("Experimental Provenance & Validation Status", expanded=False):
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
                val_rows.append(
                    {
                        "Task": task_name,
                        "Cond A Median Val F1": f"{cond_a.get('median', 0.0):.6f}",
                        "Cond B Median Val F1": f"{cond_b.get('median', 0.0):.6f}",
                        "Adopted": adoptions.get(task_name, "—"),
                        "Representative Model": f"{rep.get('run_name', '—')} (Seed {rep.get('seed', '—')})",
                    }
                )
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

    with st.expander("Limitations & Disclaimers", expanded=False):
        st.markdown(
            """
        - **Uncalibrated Scores:** Displayed logit deltas are not calibrated probabilities and do not indicate legal severity or financial risk magnitude.
        - **Chunk-Level Primary Metric:** Validation selection used chunk-level binary clause-presence F1 (`class_1_f1`), which does not by itself measure exact span boundary accuracy.
        - **Application Limits:** The 1 MB upload and 50,000-character text limits are application safety guards, not measured model capacity limits.
        - **Memory Footprint:** All three Condition A models remain cached in memory after a full analysis (~2.1–2.2 GiB peak RSS on CPU; see `docs/deployment_validation.md`).
        - **Not Legal Advice:** RiskLoop is an exploratory research and portfolio ML project; outputs require independent human review.
        """
        )

    # Disclaimer Footer
    st.markdown(
        '<div class="disclaimer-footer">'
        "RiskLoop is a portfolio machine learning project demonstrating contract clause detection on CUAD v1 with Legal-BERT. "
        "Outputs are uncalibrated model predictions and do not constitute legal advice."
        "</div>",
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
