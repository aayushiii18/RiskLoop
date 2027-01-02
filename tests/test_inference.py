"""Unit tests for RiskLoop Inference Engine and Model Loader.

SRD Traceability: FR-14..FR-16, FR-21, FR-22, FR-26, FR-37, NFR-06..NFR-08
"""

import os
import json
import hashlib
import pytest
import torch
import subprocess
import sys
from pathlib import Path
from unittest.mock import patch, MagicMock

from riskloop.inference.loader import (
    HF_REPO_ID,
    HF_REVISION,
    ModelLoader,
    REPRESENTATIVE_RUN_MAPPING,
)
from riskloop.inference.predictor import RiskLoopPredictor, decode_inference_chunk_logits
from riskloop.models.single_task import SingleTaskModel


def test_model_loader_task_validation():
    """Verify ModelLoader handles invalid tasks with descriptive ValueError."""
    loader = ModelLoader()
    with pytest.raises(ValueError, match="Unsupported task"):
        loader.load_model_for_task("Invalid Task Name")


def test_model_loader_checkpoint_overrides(tmp_path):
    """Verify ModelLoader respects custom checkpoint_overrides."""
    fake_ckpt = tmp_path / "fake_model.pt"
    fake_ckpt.write_text("dummy")

    loader = ModelLoader(
        base_dir=tmp_path,
        checkpoint_overrides={"Cap On Liability": fake_ckpt}
    )
    resolved = loader.resolve_checkpoint_path("Cap On Liability")
    assert resolved == fake_ckpt.resolve()


def test_model_loader_missing_checkpoint(tmp_path):
    """Verify ModelLoader returns None when checkpoint files do not exist."""
    loader = ModelLoader(base_dir=tmp_path)
    resolved = loader.resolve_checkpoint_path("Cap On Liability")
    assert resolved is None


def test_decode_inference_chunk_logits_special_token_masking():
    """Deterministic test verifying special tokens ([CLS], [SEP], [PAD]) are masked out from evidence spans."""
    batch_size = 1
    seq_len = 512

    start_logits = torch.zeros((batch_size, seq_len))
    end_logits = torch.zeros((batch_size, seq_len))
    attention_mask = torch.ones((batch_size, seq_len), dtype=torch.long)
    attention_mask[:, 100:] = 0  # Tokens >= 100 are padded

    # Mock offsets: [0, 0] for CLS (0), text for 1..10, [0, 0] for SEP (11), [0, 0] for PAD (12..511)
    chunk_offsets = [[ [0, 0] if i in (0, 11) or i >= 12 else [i * 5, (i + 1) * 5] for i in range(seq_len) ]]

    # Set highest logits on [SEP] token (index 11)
    start_logits[0, 11] = 100.0
    end_logits[0, 11] = 100.0

    # Set moderate logits on valid text tokens (start 2, end 5)
    start_logits[0, 2] = 5.0
    end_logits[0, 5] = 4.0

    # No-answer score at token 0 ([CLS]) = 0 + 0 = 0.0
    start_logits[0, 0] = 1.0
    end_logits[0, 0] = 1.0

    scores, spans = decode_inference_chunk_logits(start_logits, end_logits, attention_mask, chunk_offsets)

    # Must select valid text tokens [2, 5] instead of special token 11 ([SEP])
    assert spans[0, 0].item() == 2
    assert spans[0, 1].item() == 5
    # Model score must equal max_valid_span (5.0 + 4.0) - no_answer (1.0 + 1.0) = 7.0
    assert abs(scores[0].item() - 7.0) < 1e-4


def test_predictor_chunking_short_text():
    """Verify tokenization and chunking for short contract text (fits in 1 chunk)."""
    predictor = RiskLoopPredictor(pretrained=False)
    text = "Neither Party shall assign this Agreement without prior written consent."
    chunks = predictor.tokenize_and_chunk(text)

    assert len(chunks) == 1
    chunk = chunks[0]
    assert chunk["chunk_idx"] == 0
    assert len(chunk["input_ids"]) == 512
    assert len(chunk["attention_mask"]) == 512
    assert chunk["chunk_offsets"][0] == [0, 0]  # CLS
    assert chunk["char_start"] == 0
    assert chunk["char_end"] == len(text)


def test_predictor_chunking_empty_text():
    """Verify tokenization and chunking for empty or whitespace text."""
    predictor = RiskLoopPredictor(pretrained=False)
    assert predictor.tokenize_and_chunk("") == []
    assert predictor.tokenize_and_chunk("   \n\t  ") == []

    result = predictor.predict("")
    assert result["contract_length_chars"] == 0
    assert result["num_chunks"] == 0
    for task_name, task_res in result["tasks"].items():
        assert task_res["detected"] is False
        assert task_res["predicted_text"] is None


def test_predictor_chunking_long_text_offset_alignment():
    """Verify sliding window chunking with 256-stride preserves precise original character offsets."""
    predictor = RiskLoopPredictor(pretrained=False)
    long_text = ("Section 1. Terms and conditions of the agreement. " * 120)
    chunks = predictor.tokenize_and_chunk(long_text)

    assert len(chunks) > 1
    for chunk in chunks:
        assert chunk["input_ids"][0] == predictor.tokenizer.cls_token_id

        # Verify every non-zero offset maps strictly within long_text bounds
        for s_char, e_char in chunk["chunk_offsets"]:
            if [s_char, e_char] != [0, 0] and s_char < e_char:
                assert 0 <= s_char < e_char <= len(long_text)
                # Verify character slice is valid text
                assert len(long_text[s_char:e_char]) > 0


def test_predictor_end_to_end_schema_and_offset_slicing():
    """Verify full prediction pipeline schema, offset validity, and text slice equality."""
    predictor = RiskLoopPredictor(pretrained=False)
    sample_text = (
        "3. ANTI-ASSIGNMENT\n"
        "Neither party may assign, transfer, or delegate any of its rights under this Agreement.\n\n"
        "4. LIMITATION OF LIABILITY\n"
        "In no event shall total liability exceed $50,000 USD."
    )

    dummy_model = SingleTaskModel(model_name=predictor.model_name, dropout_prob=0.1, pretrained=False)
    dummy_model.eval()
    with patch.object(predictor.loader, "load_model_for_task", return_value=dummy_model):
        result = predictor.predict(sample_text)

    assert "contract_length_chars" in result
    assert result["contract_length_chars"] == len(sample_text)
    assert "num_chunks" in result
    assert result["num_chunks"] >= 1
    assert "tasks" in result

    tasks = result["tasks"]
    assert "Cap On Liability" in tasks
    assert "Anti-Assignment" in tasks
    assert "Termination For Convenience" in tasks

    for task_name, res in tasks.items():
        assert res["task"] == task_name
        assert isinstance(res["detected"], bool)
        assert isinstance(res["model_score"], float)
        assert "model" in res
        assert "seed" in res

        # ENFORCE RULE: Never detected=True with predicted_text=None/N/A
        if res["detected"]:
            assert res["predicted_text"] is not None
            c_start = res["character_start"]
            c_end = res["character_end"]
            assert c_start is not None and c_end is not None
            assert 0 <= c_start < c_end <= len(sample_text)
            assert sample_text[c_start:c_end] == res["predicted_text"]
        else:
            assert res["predicted_text"] is None
            assert res["character_start"] is None
            assert res["character_end"] is None


def test_predict_contract_cli_help():
    """Verify predict_contract.py CLI tool responds to --help."""
    script_path = Path(__file__).parent.parent / "scripts" / "predict_contract.py"
    cmd = [sys.executable, str(script_path), "--help"]
    res = subprocess.run(cmd, capture_output=True, text=True)
    assert res.returncode == 0
    assert "RiskLoop Contract Risk Analysis CLI" in res.stdout


def test_predict_contract_cli_execution(monkeypatch, capsys):
    """Verify predict_contract.py execution with sample file and --json flag."""
    import importlib.util

    script_path = Path(__file__).parent.parent / "scripts" / "predict_contract.py"
    sample_path = Path(__file__).parent.parent / "examples" / "sample_contract_nda.txt"

    spec = importlib.util.spec_from_file_location("predict_contract", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    fake_result = {
        "contract_length_chars": 100,
        "num_chunks": 1,
        "model_version": "test",
        "tasks": {
            t: {
                "task": t,
                "detected": False,
                "model_score": -1.0,
                "best_chunk_index": 0,
                "character_start": None,
                "character_end": None,
                "predicted_text": None,
                "model": info["run_name"],
                "seed": info["seed"],
            }
            for t, info in REPRESENTATIVE_RUN_MAPPING.items()
        },
    }

    mock_predictor = MagicMock()
    mock_predictor.predict.return_value = fake_result
    monkeypatch.setattr(mod, "RiskLoopPredictor", lambda base_dir=None: mock_predictor)
    monkeypatch.setattr(sys, "argv", [str(script_path), "--file", str(sample_path), "--json"])

    mod.main()
    out = capsys.readouterr().out
    data = json.loads(out)
    assert "contract_length_chars" in data
    assert "tasks" in data
    assert "Cap On Liability" in data["tasks"]

    for task_name, task_res in data["tasks"].items():
        if task_res["detected"]:
            assert task_res["predicted_text"] is not None
            assert task_res["character_start"] is not None
            assert task_res["character_end"] is not None
        else:
            assert task_res["predicted_text"] is None


def test_predict_contract_cli_error_handling(monkeypatch, capsys):
    """Verify CLI prints clear error and exits non-zero when checkpoint resolution fails."""
    import importlib.util

    script_path = Path(__file__).parent.parent / "scripts" / "predict_contract.py"
    spec = importlib.util.spec_from_file_location("predict_contract_err", script_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)

    mock_predictor = MagicMock()
    mock_predictor.predict.side_effect = RuntimeError("Failed to download checkpoint from HF")
    monkeypatch.setattr(mod, "RiskLoopPredictor", lambda base_dir=None: mock_predictor)
    monkeypatch.setattr(sys, "argv", [str(script_path), "--text", "Sample contract text.", "--json"])

    with pytest.raises(SystemExit) as exc_info:
        mod.main()

    assert exc_info.value.code == 1
    err = capsys.readouterr().err
    assert "Failed to download checkpoint from HF" in err


# --- Phase D.4: Lazy Hugging Face Checkpoint Resolution Tests ---


def _write_fake_file(path: Path, content: bytes = b"fake-weights") -> tuple:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return len(content), hashlib.sha256(content).hexdigest()


def test_resolution_priority_override_over_all(tmp_path):
    """Explicit local override takes priority over canonical, reproduction, and remote."""
    info = REPRESENTATIVE_RUN_MAPPING["Cap On Liability"]
    override_p = tmp_path / "override.pt"
    canonical_p = tmp_path / info["default_rel_path"]
    repro_p = tmp_path / info["alt_rel_path"]
    _write_fake_file(override_p)
    _write_fake_file(canonical_p)
    _write_fake_file(repro_p)

    loader = ModelLoader(
        base_dir=tmp_path,
        checkpoint_overrides={"Cap On Liability": override_p},
    )
    with patch("huggingface_hub.hf_hub_download") as mock_dl:
        resolved = loader.resolve_checkpoint_path("Cap On Liability", allow_remote=True)
        assert resolved == override_p.resolve()
        mock_dl.assert_not_called()


def test_resolution_priority_canonical_over_repro_and_remote(tmp_path):
    """Canonical local checkpoint takes priority over reproduction fallback and remote."""
    info = REPRESENTATIVE_RUN_MAPPING["Anti-Assignment"]
    canonical_p = tmp_path / info["default_rel_path"]
    repro_p = tmp_path / info["alt_rel_path"]
    _write_fake_file(canonical_p)
    _write_fake_file(repro_p)

    loader = ModelLoader(base_dir=tmp_path)
    with patch("huggingface_hub.hf_hub_download") as mock_dl:
        resolved = loader.resolve_checkpoint_path("Anti-Assignment", allow_remote=True)
        assert resolved == canonical_p.resolve()
        mock_dl.assert_not_called()


def test_resolution_priority_repro_over_remote(tmp_path):
    """Local reproduction fallback takes priority over Hugging Face remote download."""
    info = REPRESENTATIVE_RUN_MAPPING["Termination For Convenience"]
    repro_p = tmp_path / info["alt_rel_path"]
    _write_fake_file(repro_p)

    loader = ModelLoader(base_dir=tmp_path)
    with patch("huggingface_hub.hf_hub_download") as mock_dl:
        resolved = loader.resolve_checkpoint_path("Termination For Convenience", allow_remote=True)
        assert resolved == repro_p.resolve()
        mock_dl.assert_not_called()


def test_centralized_constants_and_remote_mapping():
    """Verify centralized HF repo/revision constants and task-to-remote filename mapping."""
    assert HF_REPO_ID == "aayushiii18/riskloop-representative-checkpoints"
    assert HF_REVISION == "def64f6384ce366b08c6b318dcf149837cb30abb"
    assert REPRESENTATIVE_RUN_MAPPING["Cap On Liability"]["remote_filename"] == "run_03_best_model.pt"
    assert REPRESENTATIVE_RUN_MAPPING["Anti-Assignment"]["remote_filename"] == "run_04_best_model.pt"
    assert REPRESENTATIVE_RUN_MAPPING["Termination For Convenience"]["remote_filename"] == "run_07_best_model.pt"


@pytest.mark.parametrize("task_name", list(REPRESENTATIVE_RUN_MAPPING.keys()))
def test_remote_download_uses_pinned_revision_and_verifies_integrity(tmp_path, monkeypatch, task_name):
    """Each task downloads its exact remote filename with pinned HF_REPO_ID and HF_REVISION."""
    fake_ckpt = tmp_path / REPRESENTATIVE_RUN_MAPPING[task_name]["remote_filename"]
    fake_size, fake_sha = _write_fake_file(fake_ckpt, b"verified-content-" + task_name.encode())

    patched_mapping = {
        k: {**v, "expected_size_bytes": fake_size, "expected_sha256": fake_sha}
        if k == task_name else v
        for k, v in REPRESENTATIVE_RUN_MAPPING.items()
    }
    monkeypatch.setattr("riskloop.inference.loader.REPRESENTATIVE_RUN_MAPPING", patched_mapping)

    loader = ModelLoader(base_dir=tmp_path)
    with patch("huggingface_hub.hf_hub_download", return_value=str(fake_ckpt)) as mock_dl:
        resolved = loader.resolve_checkpoint_path(task_name, allow_remote=True)
        assert resolved == fake_ckpt.resolve()
        mock_dl.assert_called_once_with(
            repo_id=HF_REPO_ID,
            filename=REPRESENTATIVE_RUN_MAPPING[task_name]["remote_filename"],
            revision=HF_REVISION,
        )


def test_lazy_download_and_cache_behavior(tmp_path):
    """Only the requested task downloads; repeat get_task_model reuses cached model instance."""
    predictor = RiskLoopPredictor(base_dir=tmp_path, pretrained=False)
    dummy_model = SingleTaskModel(model_name=predictor.model_name, dropout_prob=0.1, pretrained=False)
    dummy_model.eval()

    with patch.object(predictor.loader, "load_model_for_task", return_value=dummy_model) as mock_load:
        m1 = predictor.get_task_model("Cap On Liability")
        m2 = predictor.get_task_model("Cap On Liability")
        assert m1 is m2
        mock_load.assert_called_once_with("Cap On Liability", pretrained=False)
        assert list(predictor.loaded_models.keys()) == ["Cap On Liability"]


def test_integrity_mismatch_size(tmp_path):
    """Downloaded checkpoint with wrong byte size raises RuntimeError."""
    fake_ckpt = tmp_path / "run_03_best_model.pt"
    _write_fake_file(fake_ckpt, b"too-short")

    loader = ModelLoader(base_dir=tmp_path)
    with patch("huggingface_hub.hf_hub_download", return_value=str(fake_ckpt)):
        with pytest.raises(RuntimeError, match="expected size"):
            loader.resolve_checkpoint_path("Cap On Liability", allow_remote=True)


def test_integrity_mismatch_sha256(tmp_path, monkeypatch):
    """Downloaded checkpoint with matching size but wrong SHA-256 raises RuntimeError."""
    fake_ckpt = tmp_path / "run_04_best_model.pt"
    fake_size, _ = _write_fake_file(fake_ckpt, b"corrupted-bytes")

    patched_mapping = {
        k: {**v, "expected_size_bytes": fake_size, "expected_sha256": "0" * 64}
        if k == "Anti-Assignment" else v
        for k, v in REPRESENTATIVE_RUN_MAPPING.items()
    }
    monkeypatch.setattr("riskloop.inference.loader.REPRESENTATIVE_RUN_MAPPING", patched_mapping)

    loader = ModelLoader(base_dir=tmp_path)
    with patch("huggingface_hub.hf_hub_download", return_value=str(fake_ckpt)):
        with pytest.raises(RuntimeError, match="expected SHA-256"):
            loader.resolve_checkpoint_path("Anti-Assignment", allow_remote=True)


def test_remote_download_failure_raises_actionable_error(tmp_path):
    """Remote download failure raises clear RuntimeError mentioning repo, revision, and fallback."""
    loader = ModelLoader(base_dir=tmp_path)
    with patch("huggingface_hub.hf_hub_download", side_effect=ConnectionError("network offline")):
        with pytest.raises(RuntimeError) as exc_info:
            loader.load_model_for_task("Termination For Convenience", pretrained=False)

    msg = str(exc_info.value)
    assert HF_REPO_ID in msg
    assert HF_REVISION in msg
    assert "run_07_best_model.pt" in msg
    assert "--checkpoint_dir" in msg


def test_no_silent_untrained_fallback_missing_explicit_checkpoint(tmp_path):
    """Explicit nonexistent checkpoint_path raises FileNotFoundError instead of loading untrained model."""
    missing = tmp_path / "does_not_exist.pt"
    loader = ModelLoader(base_dir=tmp_path)
    with pytest.raises(FileNotFoundError, match="not found"):
        loader.load_model_for_task("Cap On Liability", checkpoint_path=missing, pretrained=False)


def test_no_download_during_startup_check(tmp_path):
    """Startup check pattern (allow_remote=False) must never invoke hf_hub_download."""
    loader_check = ModelLoader(base_dir=tmp_path)
    with patch("huggingface_hub.hf_hub_download") as mock_dl:
        missing_ckpts = [
            t for t in REPRESENTATIVE_RUN_MAPPING
            if loader_check.resolve_checkpoint_path(t, allow_remote=False) is None
        ]
        assert len(missing_ckpts) == 3
        mock_dl.assert_not_called()


def test_safe_deserialization_strict_load_and_device_placement(tmp_path):
    """Verify torch.load uses weights_only=True, map_location='cpu', strict=True, and places model on device."""
    fake_ckpt = tmp_path / "safe_model.pt"
    _write_fake_file(fake_ckpt, b"placeholder")

    loader = ModelLoader(base_dir=tmp_path, device="cpu")
    dummy_model = SingleTaskModel(model_name=loader.model_name, dropout_prob=0.1, pretrained=False)
    valid_state = dummy_model.state_dict()

    orig_lsd = SingleTaskModel.load_state_dict
    recorded_strict = []

    def spy_lsd(self, state_dict, strict=True, assign=False):
        recorded_strict.append(strict)
        return orig_lsd(self, state_dict, strict=strict, assign=assign)

    with patch("riskloop.inference.loader.torch.load", return_value=valid_state) as mock_load, \
         patch.object(SingleTaskModel, "load_state_dict", spy_lsd):
        loaded = loader.load_model_for_task("Cap On Liability", checkpoint_path=fake_ckpt, pretrained=False)

    mock_load.assert_called_once_with(fake_ckpt.resolve(), map_location="cpu", weights_only=True)
    assert recorded_strict == [True]
    assert not loaded.training
    assert next(loaded.parameters()).device == torch.device("cpu")


def test_strict_load_rejects_mismatched_state_dict(tmp_path):
    """Verify load_model_for_task fails clearly when checkpoint keys do not match SingleTaskModel."""
    fake_ckpt = tmp_path / "bad_state.pt"
    _write_fake_file(fake_ckpt, b"placeholder")

    loader = ModelLoader(base_dir=tmp_path, device="cpu")
    with patch("riskloop.inference.loader.torch.load", return_value={"unexpected.key": torch.zeros(1)}):
        with pytest.raises(RuntimeError, match="Failed to load checkpoint weights"):
            loader.load_model_for_task("Cap On Liability", checkpoint_path=fake_ckpt, pretrained=False)


# --- Phase 6.3A: Deterministic Inference Regression Tests ---

_EXPECTED_TASK_KEYS = {
    "task",
    "detected",
    "model_score",
    "best_chunk_index",
    "character_start",
    "character_end",
    "predicted_text",
    "model",
    "seed",
}


def _make_stub_predictor() -> RiskLoopPredictor:
    """Create a lightweight RiskLoopPredictor without loading tokenizer or model weights."""
    predictor = RiskLoopPredictor.__new__(RiskLoopPredictor)
    predictor.device = torch.device("cpu")
    predictor.loaded_models = {}
    return predictor


def _make_synthetic_chunk(chunk_idx: int, token_offsets: list, char_start: int, char_end: int) -> dict:
    """Build a 512-token synthetic chunk dict with controlled character offsets."""
    seq_len = 512
    offsets = [[0, 0]] + [list(o) for o in token_offsets] + [[0, 0]]
    n_valid = len(offsets)
    pad_len = seq_len - n_valid
    offsets.extend([[0, 0]] * pad_len)
    return {
        "chunk_idx": chunk_idx,
        "input_ids": [101] + [1000] * len(token_offsets) + [102] + [0] * pad_len,
        "attention_mask": [1] * n_valid + [0] * pad_len,
        "token_type_ids": [0] * seq_len,
        "chunk_offsets": offsets,
        "char_start": char_start,
        "char_end": char_end,
    }


def _make_controlled_model(per_chunk_specs: list):
    """Return a callable mock model emitting deterministic start/end logits per chunk.

    Each spec is (no_answer_start, no_answer_end, span_tok_start, span_tok_end, span_start_logit, span_end_logit).
    """
    def _forward(input_ids, attention_mask, token_type_ids):
        batch_size, seq_len = input_ids.shape
        start_logits = torch.full((batch_size, seq_len), -50.0, dtype=torch.float32)
        end_logits = torch.full((batch_size, seq_len), -50.0, dtype=torch.float32)
        for b, (na_s, na_e, s_idx, e_idx, s_val, e_val) in enumerate(per_chunk_specs):
            start_logits[b, 0] = na_s
            end_logits[b, 0] = na_e
            start_logits[b, s_idx] = s_val
            end_logits[b, e_idx] = e_val
        return {"start_logits": start_logits, "end_logits": end_logits}

    return _forward


def test_predict_task_selects_highest_scoring_later_overlapping_chunk():
    """Later overlapping chunk with higher logit delta must win and slice exact original text."""
    contract = "Intro text. Shared preamble. Liability capped at $100,000. Closing terms."
    shared_start = contract.index("Shared preamble.")
    target = "Liability capped at $100,000."
    t_start = contract.index(target)
    t_end = t_start + len(target)

    # Chunk 0 covers Intro + Shared + target
    chunk0 = _make_synthetic_chunk(
        0,
        [[0, 11], [shared_start, shared_start + 16], [t_start, t_end]],
        char_start=0,
        char_end=t_end,
    )
    # Chunk 1 overlaps on Shared + target + Closing
    chunk1 = _make_synthetic_chunk(
        1,
        [[shared_start, shared_start + 16], [t_start, t_end], [t_end + 1, len(contract)]],
        char_start=shared_start,
        char_end=len(contract),
    )

    predictor = _make_stub_predictor()
    # Chunk 0 score: (1.0 + 1.0) - (0.0 + 0.0) = +2.0
    # Chunk 1 score: (3.5 + 3.0) - (0.0 + 0.0) = +6.5 (winner, token index 2..2)
    stub_model = _make_controlled_model([
        (0.0, 0.0, 3, 3, 1.0, 1.0),
        (0.0, 0.0, 2, 2, 3.5, 3.0),
    ])
    predictor.loaded_models["Cap On Liability"] = stub_model

    res = predictor.predict_task_for_chunks("Cap On Liability", contract, [chunk0, chunk1])
    assert set(res.keys()) == _EXPECTED_TASK_KEYS
    assert res["task"] == "Cap On Liability"
    assert res["detected"] is True
    assert res["best_chunk_index"] == 1
    assert res["model_score"] == 6.5
    assert res["character_start"] == t_start
    assert res["character_end"] == t_end
    assert res["predicted_text"] == target
    assert contract[res["character_start"]:res["character_end"]] == res["predicted_text"]
    assert res["model"] == "run_03"
    assert res["seed"] == 44


def test_predict_task_negative_score_returns_no_evidence():
    """Negative logit delta must return detected=False with null evidence fields."""
    contract = "Section 2. Neither party may assign this Agreement."
    chunk = _make_synthetic_chunk(0, [[0, 10], [11, len(contract)]], 0, len(contract))

    predictor = _make_stub_predictor()
    # Score: (1.0 + 0.5) - (2.0 + 1.0) = -1.5
    predictor.loaded_models["Anti-Assignment"] = _make_controlled_model([
        (2.0, 1.0, 2, 2, 1.0, 0.5),
    ])

    res = predictor.predict_task_for_chunks("Anti-Assignment", contract, [chunk])
    assert set(res.keys()) == _EXPECTED_TASK_KEYS
    assert res["detected"] is False
    assert res["model_score"] == -1.5
    assert res["best_chunk_index"] == 0
    assert res["character_start"] is None
    assert res["character_end"] is None
    assert res["predicted_text"] is None
    assert res["model"] == "run_04"
    assert res["seed"] == 42


def test_predict_task_zero_score_boundary_is_not_detected():
    """Exactly-zero logit delta must NOT trigger detection (strict best_score > 0.0 rule)."""
    contract = "Section 3. Either party may terminate on thirty days notice."
    chunk = _make_synthetic_chunk(0, [[0, 10], [11, len(contract)]], 0, len(contract))

    predictor = _make_stub_predictor()
    # Score: (2.0 + 2.0) - (2.0 + 2.0) = 0.0 exactly
    predictor.loaded_models["Termination For Convenience"] = _make_controlled_model([
        (2.0, 2.0, 2, 2, 2.0, 2.0),
    ])

    res = predictor.predict_task_for_chunks("Termination For Convenience", contract, [chunk])
    assert set(res.keys()) == _EXPECTED_TASK_KEYS
    assert res["detected"] is False
    assert res["model_score"] == 0.0
    assert res["character_start"] is None
    assert res["character_end"] is None
    assert res["predicted_text"] is None
    assert res["model"] == "run_07"
    assert res["seed"] == 42


def test_predict_schema_consistency_across_tasks_and_outcomes():
    """Full predict() must produce a consistent schema across positive, zero, and negative tasks."""
    contract = "Alpha clause. Beta liability capped at $50. Gamma end."
    target = "Beta liability capped at $50."
    t_start = contract.index(target)
    t_end = t_start + len(target)

    chunk0 = _make_synthetic_chunk(0, [[0, 13], [t_start, t_end]], 0, t_end)
    chunk1 = _make_synthetic_chunk(1, [[t_start, t_end], [t_end + 1, len(contract)]], t_start, len(contract))

    predictor = _make_stub_predictor()
    predictor.loaded_models = {
        "Cap On Liability": _make_controlled_model([
            (0.0, 0.0, 2, 2, 0.5, 0.5),  # +1.0
            (0.0, 0.0, 1, 1, 2.5, 2.5),  # +5.0 (winner)
        ]),
        "Anti-Assignment": _make_controlled_model([
            (1.5, 1.5, 2, 2, 1.5, 1.5),  # 0.0 (boundary)
            (1.5, 1.5, 1, 1, 1.0, 1.0),  # -1.0
        ]),
        "Termination For Convenience": _make_controlled_model([
            (2.0, 1.0, 2, 2, 0.5, 0.5),  # -2.0
            (2.0, 1.0, 1, 1, 0.0, 0.0),  # -3.0
        ]),
    }

    with patch.object(predictor, "tokenize_and_chunk", return_value=[chunk0, chunk1]):
        payload = predictor.predict(contract)

    assert set(payload.keys()) == {"contract_length_chars", "num_chunks", "model_version", "tasks"}
    assert payload["contract_length_chars"] == len(contract)
    assert payload["num_chunks"] == 2
    assert set(payload["tasks"].keys()) == set(REPRESENTATIVE_RUN_MAPPING.keys())

    for task_name, res in payload["tasks"].items():
        assert set(res.keys()) == _EXPECTED_TASK_KEYS
        assert res["task"] == task_name
        assert res["model"] == REPRESENTATIVE_RUN_MAPPING[task_name]["run_name"]
        assert res["seed"] == REPRESENTATIVE_RUN_MAPPING[task_name]["seed"]

    cap = payload["tasks"]["Cap On Liability"]
    assert cap["detected"] is True
    assert cap["best_chunk_index"] == 1
    assert cap["model_score"] == 5.0
    assert cap["predicted_text"] == target
    assert contract[cap["character_start"]:cap["character_end"]] == target

    anti = payload["tasks"]["Anti-Assignment"]
    assert anti["detected"] is False
    assert anti["model_score"] == 0.0
    assert anti["predicted_text"] is None

    term = payload["tasks"]["Termination For Convenience"]
    assert term["detected"] is False
    assert term["model_score"] == -2.0
    assert term["predicted_text"] is None
