"""Unit and lightweight AppTest coverage for RiskLoop Streamlit app helpers.

Skips gracefully when Streamlit optional UI dependencies are not installed.
"""

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

pytest.importorskip("streamlit")

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import app  # noqa: E402


# --- Upload decoding & encoding tests ---


def test_decode_uploaded_bytes_valid_utf8():
    raw = "Neither party may assign this Agreement.".encode("utf-8")
    assert app.decode_uploaded_bytes(raw) == "Neither party may assign this Agreement."


def test_decode_uploaded_bytes_valid_utf8_bom():
    raw = "\ufeffSection 1. Limitation of Liability.".encode("utf-8")
    decoded = app.decode_uploaded_bytes(raw)
    assert decoded == "Section 1. Limitation of Liability."
    assert not decoded.startswith("\ufeff")


def test_decode_uploaded_bytes_invalid_encoding():
    raw = b"\xff\xfe\x00\x80invalid-utf8"
    with pytest.raises(ValueError, match="UTF-8"):
        app.decode_uploaded_bytes(raw)


def test_decode_uploaded_bytes_size_boundary():
    exact_limit = b"a" * app.MAX_UPLOAD_BYTES
    assert len(app.decode_uploaded_bytes(exact_limit)) == app.MAX_UPLOAD_BYTES

    over_limit = b"a" * (app.MAX_UPLOAD_BYTES + 1)
    with pytest.raises(ValueError, match="too large"):
        app.decode_uploaded_bytes(over_limit)


# --- Contract text validation tests ---


def test_validate_contract_text_empty_and_whitespace():
    assert app.validate_contract_text("") is not None
    assert app.validate_contract_text("   \n\t  ") is not None


def test_validate_contract_text_char_limit_boundary():
    assert app.validate_contract_text("x" * app.MAX_CONTRACT_CHARS) is None
    err = app.validate_contract_text("x" * (app.MAX_CONTRACT_CHARS + 1))
    assert err is not None
    assert "application" in err.lower()
    assert f"{app.MAX_CONTRACT_CHARS:,}" in err


# --- Session state / stale prediction tests ---


def test_should_clear_stale_prediction_on_text_or_source_change():
    state = {
        "prediction": {"tasks": {}},
        "analyzed_source": "Sample NDA Demo",
        "analyzed_text": "Original contract text.",
    }
    assert app.should_clear_stale_prediction(state, "Sample NDA Demo", "Original contract text.") is False
    assert app.should_clear_stale_prediction(state, "Sample Services Agreement Demo", "Original contract text.") is True
    assert app.should_clear_stale_prediction(state, "Sample NDA Demo", "Modified contract text.") is True
    assert app.should_clear_stale_prediction({}, "Sample NDA Demo", "Original contract text.") is False


def test_clear_prediction_state_removes_only_prediction_keys():
    state = {
        "prediction": {"tasks": {}},
        "analyzed_source": "Sample NDA Demo",
        "analyzed_text": "Text",
        "unrelated_key": "keep-me",
    }
    app.clear_prediction_state(state)
    assert "prediction" not in state
    assert "analyzed_source" not in state
    assert "analyzed_text" not in state
    assert state["unrelated_key"] == "keep-me"


# --- HTML escaping & evidence highlighting tests ---


def test_format_evidence_context_html_escapes_markup():
    text = "Intro <script>alert(1)</script> Liability capped at $100. <b>End</b>"
    start = text.index("Liability")
    end = text.index("$100.") + len("$100.")
    rendered = app.format_evidence_context_html(text, start, end, context_chars=50)

    assert rendered is not None
    assert "<script>" not in rendered
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in rendered
    assert "<b>End</b>" not in rendered
    assert "&lt;b&gt;End&lt;/b&gt;" in rendered
    assert '<span class="highlight-span">Liability capped at $100.</span>' in rendered


@pytest.mark.parametrize(
    "start,end",
    [(-1, 5), (10, 10), (15, 5), (0, 999)],
)
def test_format_evidence_context_html_rejects_invalid_offsets(start, end):
    assert app.format_evidence_context_html("Short contract text.", start, end) is None


def test_format_evidence_context_html_validates_expected_text():
    text = "Section 1. Liability shall not exceed $50,000."
    start = text.index("Liability")
    end = text.index("$50,000.") + len("$50,000.")

    # Matching evidence and offsets
    ok_html = app.format_evidence_context_html(text, start, end, expected_text="Liability shall not exceed $50,000.")
    assert ok_html is not None
    assert '<span class="highlight-span">Liability shall not exceed $50,000.</span>' in ok_html

    # Valid offsets but mismatched predicted_text
    assert app.format_evidence_context_html(text, start, end, expected_text="Different clause text.") is None


# --- Lightweight Streamlit AppTest workflows (fully mocked) ---


def _make_fake_prediction(contract_text: str, detected: bool = False) -> dict:
    snippet = contract_text[:10] if detected and len(contract_text) >= 10 else None
    tasks = {}
    for task_name, info in app.REPRESENTATIVE_RUN_MAPPING.items():
        tasks[task_name] = {
            "task": task_name,
            "detected": detected and snippet is not None,
            "model_score": 2.5 if detected else -1.5,
            "best_chunk_index": 0,
            "character_start": 0 if detected and snippet else None,
            "character_end": len(snippet) if detected and snippet else None,
            "predicted_text": snippet,
            "model": info["run_name"],
            "seed": info["seed"],
        }
    return {
        "contract_length_chars": len(contract_text),
        "num_chunks": 1,
        "model_version": "mock-test",
        "tasks": tasks,
    }


def test_streamlit_apptest_workflows_and_stale_clearing():
    pytest.importorskip("streamlit.testing.v1")
    from streamlit.testing.v1 import AppTest

    app_path = str(REPO_ROOT / "app.py")
    mock_predictor = MagicMock()
    mock_predictor.predict.side_effect = lambda txt: _make_fake_prediction(txt, detected=False)

    with patch("riskloop.inference.predictor.RiskLoopPredictor", return_value=mock_predictor):
        at = AppTest.from_file(app_path, default_timeout=15)
        at.run()

        # 1. Successful analysis on default sample contract (negative prediction -> no evidence highlight)
        at.button[0].click().run()
        assert "prediction" in at.session_state
        assert mock_predictor.predict.call_count == 1
        assert any("No target risk clauses were detected" in i.value for i in at.info)

        # 2. Unchanged input preserves valid results across rerun
        at.run()
        assert "prediction" in at.session_state

        # 3. Switching input source (Sample Contract -> Paste Text) clears old results
        at.sidebar.radio[0].set_value("Paste Text").run()
        assert "prediction" not in at.session_state

        # 4. Empty pasted input never invokes inference
        at.button[0].click().run()
        assert "prediction" not in at.session_state
        assert mock_predictor.predict.call_count == 1
        assert any("non-empty" in e.value for e in at.error)

        # 5. Oversized pasted input never invokes inference
        at.sidebar.text_area[0].set_value("x" * (app.MAX_CONTRACT_CHARS + 1)).run()
        at.button[0].click().run()
        assert "prediction" not in at.session_state
        assert mock_predictor.predict.call_count == 1
        assert any("50,000" in e.value for e in at.error)

        # 6. Successful analysis on pasted text, then editing pasted text clears old results
        at.sidebar.text_area[0].set_value("First pasted contract text.").run()
        at.button[0].click().run()
        assert "prediction" in at.session_state
        assert mock_predictor.predict.call_count == 2

        at.sidebar.text_area[0].set_value("Edited pasted contract text.").run()
        assert "prediction" not in at.session_state

        # 7. Failed analysis after successful analysis clears old results
        at.button[0].click().run()
        assert "prediction" in at.session_state
        assert mock_predictor.predict.call_count == 3

        mock_predictor.predict.side_effect = RuntimeError("mocked failure")
        at.button[0].click().run()
        assert "prediction" not in at.session_state
        assert any("Model loading or inference failed" in e.value for e in at.error)
