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


def test_format_evidence_context_html_preserves_line_breaks_and_numbered_clauses():
    text = (
        "4. LIMITATION OF LIABILITY\n"
        "Total liability shall not exceed $50,000.\n\n"
        "5. TERMINATION FOR CONVENIENCE\n"
        "<img src=x onerror=alert(1)> Notice period is 30 days."
    )
    start = text.index("Total liability")
    end = text.index("$50,000.") + len("$50,000.")
    rendered = app.format_evidence_context_html(text, start, end, context_chars=300, expected_text=text[start:end])

    assert rendered is not None
    # HTML escaped BEFORE adding <br>
    assert "<img" not in rendered
    assert "&lt;img src=x onerror=alert(1)&gt;" in rendered
    # Line breaks converted to <br> so Markdown does not reinterpret "5." as <ol>
    assert "\n" not in rendered
    assert "<br><br>5. TERMINATION FOR CONVENIENCE<br>" in rendered
    assert "&hellip;" not in rendered


def test_format_evidence_context_html_adds_ellipsis_on_truncation():
    text = ("A" * 50) + " TARGET CLAUSE " + ("B" * 50)
    start = text.index("TARGET CLAUSE")
    end = start + len("TARGET CLAUSE")
    rendered = app.format_evidence_context_html(text, start, end, context_chars=10, expected_text="TARGET CLAUSE")

    assert rendered is not None
    assert rendered.startswith('<div class="context-box">&hellip; ')
    assert rendered.endswith(' &hellip;</div>')
    assert '<span class="highlight-span">TARGET CLAUSE</span>' in rendered


def test_inject_custom_css_called_inside_main():
    import inspect

    source = inspect.getsource(app.main)
    assert "_inject_custom_css()" in source
    assert "<style>" in app._CUSTOM_CSS
    assert "textarea:disabled" in app._CUSTOM_CSS


# --- JSON export & task card rendering tests ---


def test_build_export_filename_sanitizes_and_defaults():
    assert app.build_export_filename("Sample NDA Demo") == "sample_nda_demo_riskloop_results.json"
    assert app.build_export_filename("my contract (v2).txt") == "my_contract_v2_riskloop_results.json"
    assert app.build_export_filename("") == "contract_riskloop_results.json"


def test_serialize_prediction_json_preserves_schema():
    import json

    pred = _make_fake_prediction("Liability capped at $100.", detected=True)
    raw_json = app.serialize_prediction_json(pred)
    parsed = json.loads(raw_json)
    assert parsed == pred


def test_render_task_card_html_detected_and_not_detected():
    detected_html = app.render_task_card_html(
        "Cap On Liability",
        {
            "detected": True,
            "model_score": 3.141593,
            "model": "run_03",
            "seed": 44,
            "character_start": 0,
            "character_end": 28,
            "predicted_text": "Cap <script>alert(1)</script>",
        },
    )
    assert "card-detected" in detected_html
    assert "badge-detected" in detected_html
    assert "DETECTED" in detected_html
    assert "Uncalibrated Logit Score" in detected_html
    assert "+3.141593" in detected_html
    assert "<script>" not in detected_html
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in detected_html

    neg_html = app.render_task_card_html(
        "Anti-Assignment",
        {
            "detected": False,
            "model_score": -1.25,
            "model": "run_04",
            "seed": 42,
            "character_start": None,
            "character_end": None,
            "predicted_text": None,
        },
    )
    assert "card-not-detected" in neg_html
    assert "badge-not-detected" in neg_html
    assert "NOT DETECTED" in neg_html
    assert "No supporting span extracted." in neg_html


def test_render_task_card_html_validates_offsets_and_substring():
    contract = "Section 1. Liability shall not exceed $50,000."
    start = contract.index("Liability")
    end = contract.index("$50,000.") + len("$50,000.")
    valid_text = contract[start:end]

    # Valid matching evidence and offsets
    valid_html = app.render_task_card_html(
        "Cap On Liability",
        {
            "detected": True,
            "model_score": 4.25,
            "model": "run_03",
            "seed": 44,
            "character_start": start,
            "character_end": end,
            "predicted_text": valid_text,
        },
        orig_text=contract,
    )
    assert f"[{start} .. {end}]" in valid_html
    assert valid_text in valid_html
    assert "Warning:" not in valid_html

    # Valid offsets, mismatched substring -> suppress snippet & offsets, preserve status & score
    mismatch_html = app.render_task_card_html(
        "Cap On Liability",
        {
            "detected": True,
            "model_score": 4.25,
            "model": "run_03",
            "seed": 44,
            "character_start": start,
            "character_end": end,
            "predicted_text": "Fabricated or mismatched clause.",
        },
        orig_text=contract,
    )
    assert "DETECTED" in mismatch_html
    assert "+4.250000" in mismatch_html
    assert "Offsets:" not in mismatch_html
    assert "Fabricated or mismatched clause." not in mismatch_html
    assert "Warning: Evidence text and character offsets are inconsistent" in mismatch_html

    # Out-of-bounds offsets -> suppress snippet & offsets, preserve status & score
    oob_html = app.render_task_card_html(
        "Cap On Liability",
        {
            "detected": True,
            "model_score": 4.25,
            "model": "run_03",
            "seed": 44,
            "character_start": 0,
            "character_end": 999,
            "predicted_text": valid_text,
        },
        orig_text=contract,
    )
    assert "DETECTED" in oob_html
    assert "+4.250000" in oob_html
    assert "Offsets:" not in oob_html
    assert valid_text not in oob_html
    assert "Warning: Evidence text and character offsets are inconsistent" in oob_html


def test_streamlit_theme_config_matches_design_palette():
    cfg_path = REPO_ROOT / ".streamlit" / "config.toml"
    content = cfg_path.read_text(encoding="utf-8")
    assert "maxUploadSize = 1" in content
    assert "gatherUsageStats = false" in content
    assert 'primaryColor = "#0D9488"' in content
    assert 'backgroundColor = "#F8FAFC"' in content
    assert 'secondaryBackgroundColor = "#FFFFFF"' in content
    assert 'textColor = "#0F172A"' in content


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

        # 0. Initial empty state is shown before analysis
        assert "prediction" not in at.session_state
        assert any("Ready to Analyze a Contract" in m.value for m in at.markdown)

        # 1. Successful analysis on default sample contract (negative prediction -> no evidence highlight)
        at.button[0].click().run()
        assert "prediction" in at.session_state
        assert mock_predictor.predict.call_count == 1
        assert any("No target risk clauses were detected" in i.value for i in at.info)
        assert not any("Ready to Analyze a Contract" in m.value for m in at.markdown)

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
