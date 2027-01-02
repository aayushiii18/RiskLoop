"""Lightweight, deterministic unit tests for scripts/benchmark_inference.py.

Covers synthetic contract generation, argument validation, RAM boundary gating,
prediction schema/offset/consistency validation, dry-run lazy imports, and
structured JSON output/exit codes using mocked resources only.
"""

import copy
import json
import subprocess
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import benchmark_inference as bi  # noqa: E402


# --- Helpers ---


def _make_memory_snapshot(
    rss_gib: float | None = 1.0,
    peak_rss_gib: float | None = 1.2,
    total_gib: float | None = 8.0,
    avail_gib: float | None = 4.0,
) -> dict[str, int | None]:
    gib = 1024 ** 3
    return {
        "rss_bytes": int(rss_gib * gib) if rss_gib is not None else None,
        "peak_rss_bytes": int(peak_rss_gib * gib) if peak_rss_gib is not None else None,
        "total_ram_bytes": int(total_gib * gib) if total_gib is not None else None,
        "available_ram_bytes": int(avail_gib * gib) if avail_gib is not None else None,
    }


def _make_valid_payload(contract_text: str, num_chunks: int = 2) -> dict:
    marker = "Neither party may assign or transfer this Agreement"
    start = contract_text.index(marker)
    end = start + len(marker)
    return {
        "contract_length_chars": len(contract_text),
        "num_chunks": num_chunks,
        "model_version": "RiskLoop Test Mock",
        "tasks": {
            "Cap On Liability": {
                "task": "Cap On Liability",
                "detected": False,
                "model_score": -1.25,
                "best_chunk_index": 0,
                "character_start": None,
                "character_end": None,
                "predicted_text": None,
                "model": "run_03",
                "seed": 44,
            },
            "Anti-Assignment": {
                "task": "Anti-Assignment",
                "detected": True,
                "model_score": 4.5,
                "best_chunk_index": num_chunks - 1,
                "character_start": start,
                "character_end": end,
                "predicted_text": contract_text[start:end],
                "model": "run_04",
                "seed": 42,
            },
            "Termination For Convenience": {
                "task": "Termination For Convenience",
                "detected": False,
                "model_score": 0.0,
                "best_chunk_index": 0,
                "character_start": None,
                "character_end": None,
                "predicted_text": None,
                "model": "run_07",
                "seed": 42,
            },
        },
    }


def _make_fake_ml_modules(
    predict_fn,
    *,
    local_exists: bool = True,
    hf_cache_hit: bool | None = None,
):
    """Build minimal fake torch/huggingface_hub/riskloop.inference modules for mocked run_benchmark tests."""
    fake_torch = types.ModuleType("torch")
    fake_torch.device = lambda spec: f"mock_device({spec})"

    fake_hf = types.ModuleType("huggingface_hub")
    fake_hf.try_to_load_from_cache = lambda repo_id, filename, revision: (
        "/tmp/fake_hf_cache/model.pt" if hf_cache_hit else None
    )
    if hf_cache_hit is True:
        fake_hf.try_to_load_from_cache = lambda repo_id, filename, revision: str(
            Path(__file__).resolve()
        )

    fake_mapping = {
        "Cap On Liability": {"remote_filename": "run_03_best_model.pt"},
        "Anti-Assignment": {"remote_filename": "run_04_best_model.pt"},
        "Termination For Convenience": {"remote_filename": "run_07_best_model.pt"},
    }

    class FakeLoader:
        def __init__(self, base_dir=None, device=None):
            self.base_dir = base_dir
            self.device = device

        def resolve_checkpoint_path(self, task_name, allow_remote=False):
            if local_exists:
                return Path(f"/mock/local/{task_name}.pt")
            if allow_remote:
                return Path(f"/mock/hf/{task_name}.pt")
            return None

    class FakePredictor:
        def __init__(self, base_dir=None, device=None, pretrained=True):
            self.base_dir = base_dir
            self.device = device
            self.pretrained = pretrained

        def get_task_model(self, task_name):
            return object()

        def predict(self, contract_text):
            return predict_fn(contract_text)

    fake_loader_mod = types.ModuleType("riskloop.inference.loader")
    fake_loader_mod.HF_REPO_ID = "mock-owner/mock-repo"
    fake_loader_mod.HF_REVISION = "0" * 40
    fake_loader_mod.REPRESENTATIVE_RUN_MAPPING = fake_mapping
    fake_loader_mod.ModelLoader = FakeLoader

    fake_predictor_mod = types.ModuleType("riskloop.inference.predictor")
    fake_predictor_mod.RiskLoopPredictor = FakePredictor

    return {
        "torch": fake_torch,
        "huggingface_hub": fake_hf,
        "riskloop.inference.loader": fake_loader_mod,
        "riskloop.inference.predictor": fake_predictor_mod,
    }


# --- Synthetic contract tests ---


@pytest.mark.parametrize(
    "target_len",
    [bi.MIN_SYNTHETIC_CONTRACT_CHARS, 1000, 5000, bi.MAX_CONTRACT_CHARS],
)
def test_build_synthetic_contract_exact_length_and_clauses(target_len: int):
    text = bi.build_synthetic_contract(target_len)
    assert len(text) == target_len
    assert "2. LIMITATION OF LIABILITY" in text
    assert "3. ANTI-ASSIGNMENT" in text
    assert "4. TERMINATION FOR CONVENIENCE" in text
    assert "The aggregate liability of either party" in text
    assert "Neither party may assign or transfer this Agreement" in text
    assert "Either party may terminate this Agreement without cause" in text
    assert text == bi.build_synthetic_contract(target_len)


def test_build_synthetic_contract_rejects_out_of_bounds():
    with pytest.raises(ValueError, match=">="):
        bi.build_synthetic_contract(bi.MIN_SYNTHETIC_CONTRACT_CHARS - 1)
    with pytest.raises(ValueError, match="exceeds"):
        bi.build_synthetic_contract(bi.MAX_CONTRACT_CHARS + 1)


# --- Length argument parsing tests ---


def test_parse_lengths_valid_sorted_and_deduplicated():
    assert bi._parse_lengths("5000, 1000, 5000, 15000") == [1000, 5000, 15000]
    assert bi._parse_lengths(str(bi.MIN_SYNTHETIC_CONTRACT_CHARS)) == [
        bi.MIN_SYNTHETIC_CONTRACT_CHARS
    ]


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "   ,  ",
        "0",
        "-500",
        str(bi.MIN_SYNTHETIC_CONTRACT_CHARS - 1),
        str(bi.MAX_CONTRACT_CHARS + 1),
        "1000,notanumber",
    ],
)
def test_parse_lengths_rejects_invalid_values(raw: str):
    with pytest.raises(ValueError):
        bi._parse_lengths(raw)


# --- Invalid CLI RAM/RSS/count arguments ---


@pytest.mark.parametrize(
    "extra_args",
    [
        ["--min-available-ram-gib", "nan"],
        ["--min-available-ram-gib", "inf"],
        ["--min-available-ram-gib=-inf"],
        ["--min-available-ram-gib", "-0.1"],
        ["--max-rss-gib", "nan"],
        ["--max-rss-gib", "inf"],
        ["--max-rss-gib=-inf"],
        ["--max-rss-gib", "0"],
        ["--max-rss-gib", "-2.0"],
        ["--repeats", "0"],
        ["--warmup", "-1"],
    ],
)
def test_main_rejects_invalid_numeric_arguments(extra_args, capsys):
    with pytest.raises(SystemExit) as exc_info:
        bi.main(["--dry-run", *extra_args])
    assert exc_info.value.code == 1
    captured = capsys.readouterr()
    assert "ERROR:" in captured.err


# --- RAM gate tests ---


def test_ram_gate_pass_and_failures():
    with patch.object(bi, "_read_memory_info_bytes", return_value=_make_memory_snapshot(rss_gib=2.0, avail_gib=4.0)):
        ok, reason, _ = bi._check_ram_gate(min_available_gib=3.0, max_rss_gib=3.0)
        assert ok is True
        assert reason is None

    with patch.object(bi, "_read_memory_info_bytes", return_value=_make_memory_snapshot(rss_gib=2.0, avail_gib=1.5)):
        ok, reason, _ = bi._check_ram_gate(min_available_gib=3.0, max_rss_gib=None)
        assert ok is False
        assert "below safety threshold" in reason

    with patch.object(bi, "_read_memory_info_bytes", return_value=_make_memory_snapshot(rss_gib=4.5, avail_gib=6.0)):
        ok, reason, _ = bi._check_ram_gate(min_available_gib=3.0, max_rss_gib=4.0)
        assert ok is False
        assert "exceeded max threshold" in reason


def test_ram_gate_unavailable_measurements_fail_safely():
    unavailable = _make_memory_snapshot(rss_gib=None, peak_rss_gib=None, total_gib=None, avail_gib=None)
    with patch.object(bi, "_read_memory_info_bytes", return_value=unavailable):
        ok, reason, _ = bi._check_ram_gate(min_available_gib=1.0, max_rss_gib=None)
        assert ok is False
        assert "unavailable" in reason.lower()

        ok, reason, _ = bi._check_ram_gate(min_available_gib=0.0, max_rss_gib=4.0)
        assert ok is False
        assert "unavailable" in reason.lower()

        ok, reason, _ = bi._check_ram_gate(min_available_gib=0.0, max_rss_gib=None)
        assert ok is True
        assert reason is None


# --- Prediction schema, offset, and consistency validation tests ---


def test_prediction_validation_passes_valid_consistent_runs():
    text = bi.build_synthetic_contract(1000)
    p1 = _make_valid_payload(text)
    p2 = copy.deepcopy(p1)
    result = bi._check_prediction_consistency(text, [p1, p2])
    assert result["passed"] is True
    assert result["all_repeats_identical"] is True
    assert result["offset_and_schema_checks_passed"] is True
    assert result["errors"] == []


def test_prediction_validation_empty_runs_fails():
    text = bi.build_synthetic_contract(1000)
    result = bi._check_prediction_consistency(text, [])
    assert result["passed"] is False
    assert result["offset_and_schema_checks_passed"] is False


def test_prediction_validation_catches_missing_and_extra_tasks():
    text = bi.build_synthetic_contract(1000)
    missing = _make_valid_payload(text)
    del missing["tasks"]["Anti-Assignment"]
    res_missing = bi._check_prediction_consistency(text, [missing])
    assert res_missing["passed"] is False
    assert any("task set mismatch" in e for e in res_missing["errors"])

    extra = _make_valid_payload(text)
    extra["tasks"]["Unexpected Task"] = copy.deepcopy(extra["tasks"]["Cap On Liability"])
    res_extra = bi._check_prediction_consistency(text, [extra])
    assert res_extra["passed"] is False
    assert any("task set mismatch" in e for e in res_extra["errors"])


@pytest.mark.parametrize("bad_score", [float("nan"), float("inf"), float("-inf"), True, "1.0", None])
def test_prediction_validation_rejects_non_finite_scores(bad_score):
    text = bi.build_synthetic_contract(1000)
    payload = _make_valid_payload(text)
    payload["tasks"]["Cap On Liability"]["model_score"] = bad_score
    res = bi._check_prediction_consistency(text, [payload])
    assert res["passed"] is False
    assert any("model_score" in e for e in res["errors"])


def test_prediction_validation_catches_schema_and_offset_errors():
    text = bi.build_synthetic_contract(1000)

    bad_len = _make_valid_payload(text)
    bad_len["contract_length_chars"] = len(text) - 1
    assert bi._check_prediction_consistency(text, [bad_len])["passed"] is False

    bad_chunks = _make_valid_payload(text)
    bad_chunks["num_chunks"] = 0
    assert bi._check_prediction_consistency(text, [bad_chunks])["passed"] is False

    bad_ver = _make_valid_payload(text)
    bad_ver["model_version"] = "   "
    assert bi._check_prediction_consistency(text, [bad_ver])["passed"] is False

    missing_field = _make_valid_payload(text)
    del missing_field["tasks"]["Cap On Liability"]["seed"]
    assert bi._check_prediction_consistency(text, [missing_field])["passed"] is False

    bad_task_name = _make_valid_payload(text)
    bad_task_name["tasks"]["Cap On Liability"]["task"] = "Wrong"
    assert bi._check_prediction_consistency(text, [bad_task_name])["passed"] is False

    bad_chunk_idx = _make_valid_payload(text, num_chunks=2)
    bad_chunk_idx["tasks"]["Anti-Assignment"]["best_chunk_index"] = 2
    assert bi._check_prediction_consistency(text, [bad_chunk_idx])["passed"] is False

    bad_text = _make_valid_payload(text)
    bad_text["tasks"]["Anti-Assignment"]["predicted_text"] = "MISMATCH"
    assert bi._check_prediction_consistency(text, [bad_text])["passed"] is False

    out_of_bounds = _make_valid_payload(text)
    out_of_bounds["tasks"]["Anti-Assignment"]["character_end"] = len(text) + 10
    assert bi._check_prediction_consistency(text, [out_of_bounds])["passed"] is False

    neg_with_evidence = _make_valid_payload(text)
    neg_with_evidence["tasks"]["Cap On Liability"]["character_start"] = 0
    neg_with_evidence["tasks"]["Cap On Liability"]["character_end"] = 5
    neg_with_evidence["tasks"]["Cap On Liability"]["predicted_text"] = text[:5]
    assert bi._check_prediction_consistency(text, [neg_with_evidence])["passed"] is False


def test_prediction_validation_catches_inconsistent_repetitions():
    text = bi.build_synthetic_contract(1000)
    p1 = _make_valid_payload(text)
    p2 = copy.deepcopy(p1)
    p2["tasks"]["Cap On Liability"]["model_score"] = -1.5
    res = bi._check_prediction_consistency(text, [p1, p2])
    assert res["passed"] is False
    assert res["all_repeats_identical"] is False
    assert res["mismatched_repeats"] == [1]


# --- Dry-run and lazy import tests ---


def test_dry_run_avoids_heavy_imports_in_fresh_subprocess():
    code = (
        "import json, sys; "
        f"sys.path.insert(0, {str(SCRIPTS_DIR)!r}); "
        "import benchmark_inference as bi; "
        "from io import StringIO; "
        "import contextlib; "
        "buf = StringIO(); "
        "code = 0\n"
        "try:\n"
        "    with contextlib.redirect_stdout(buf):\n"
        "        bi.main(['--dry-run'])\n"
        "except SystemExit as e:\n"
        "    code = e.code\n"
        "assert code == 0, f'expected 0 got {code}'\n"
        "for mod in ('torch', 'transformers', 'huggingface_hub'):\n"
        "    assert mod not in sys.modules, f'heavy module imported: {mod}'\n"
        "data = json.loads(buf.getvalue())\n"
        "assert data['mode'] == 'dry_run'\n"
        "assert data['device'] == 'cpu'\n"
        "assert data['min_contract_chars'] == bi.MIN_SYNTHETIC_CONTRACT_CHARS\n"
        "print('OK')"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=15)
    assert proc.returncode == 0, proc.stderr
    assert proc.stdout.strip() == "OK"


def test_dry_run_writes_json_output_file(tmp_path: Path, capsys):
    out_file = tmp_path / "nested" / "dry_run.json"
    with pytest.raises(SystemExit) as exc_info:
        bi.main(["--dry-run", "--lengths", "1000,2000", "--output", str(out_file)])
    assert exc_info.value.code == 0
    assert out_file.exists()
    data = json.loads(out_file.read_text(encoding="utf-8"))
    assert data["planned_lengths_chars"] == [1000, 2000]
    assert "boundary checks" in data["ram_gate_note"].lower()
    assert json.loads(capsys.readouterr().out)["mode"] == "dry_run"


# --- Mocked run_benchmark JSON output & exit code tests ---


def test_run_benchmark_success_structured_json(tmp_path: Path, capsys):
    out_file = tmp_path / "bench_ok.json"
    fake_mods = _make_fake_ml_modules(lambda text: _make_valid_payload(text), local_exists=True)

    with patch.dict(sys.modules, fake_mods), patch.object(
        bi, "_read_memory_info_bytes", return_value=_make_memory_snapshot(rss_gib=1.5, peak_rss_gib=1.8, avail_gib=5.0)
    ):
        with pytest.raises(SystemExit) as exc_info:
            bi.main(["--lengths", "1000", "--repeats", "2", "--warmup", "1", "--output", str(out_file)])

    assert exc_info.value.code == 0
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["status"] == "completed"
    assert report["stopped_early"] is False
    assert report["validation_passed"] is True
    assert report["validation_errors"] == []
    assert report["configured_hf_repo_id"] == "mock-owner/mock-repo"
    assert report["configured_hf_revision"] == "0" * 40
    assert "cumulative_peak_rss_mib" in report
    entry = report["benchmarks"][0]
    assert entry["actual_length_chars"] == 1000
    assert entry["num_chunks"] == 2
    assert len(entry["latencies_seconds"]) == 2
    assert "cumulative_process_peak_rss_mib" in entry
    assert entry["consistency"]["passed"] is True
    cap_res = report["checkpoint_resolution"]["Cap On Liability"]
    assert cap_res["resolution_source"] == "local_path"
    assert cap_res["local_path_before_resolve"] is True
    assert cap_res["integrity_verified_by_loader"] is False
    assert json.loads(capsys.readouterr().out)["status"] == "completed"


def test_run_benchmark_hf_fallback_distinguishes_cache_status():
    fake_mods = _make_fake_ml_modules(
        lambda text: _make_valid_payload(text),
        local_exists=False,
        hf_cache_hit=True,
    )
    args = bi.parse_args(["--lengths", "1000", "--repeats", "1", "--warmup", "0"])
    with patch.dict(sys.modules, fake_mods), patch.object(
        bi, "_read_memory_info_bytes", return_value=_make_memory_snapshot(rss_gib=1.5, peak_rss_gib=1.8, avail_gib=5.0)
    ):
        report, exit_code = bi.run_benchmark(args, [1000])

    assert exit_code == 0
    cap_res = report["checkpoint_resolution"]["Cap On Liability"]
    assert cap_res["resolution_source"] == "huggingface_hub"
    assert cap_res["local_path_before_resolve"] is False
    assert cap_res["hf_cache_before_resolve"] is True
    assert cap_res["integrity_verified_by_loader"] is True


def test_run_benchmark_validation_failure_exits_nonzero_with_json(tmp_path: Path):
    out_file = tmp_path / "bench_bad.json"
    call_count = {"n": 0}

    def flaky_predict(text: str):
        call_count["n"] += 1
        payload = _make_valid_payload(text)
        if call_count["n"] == 2:
            payload["tasks"]["Cap On Liability"]["model_score"] = float("nan")
        return payload

    fake_mods = _make_fake_ml_modules(flaky_predict, local_exists=True)
    with patch.dict(sys.modules, fake_mods), patch.object(
        bi, "_read_memory_info_bytes", return_value=_make_memory_snapshot(rss_gib=1.5, peak_rss_gib=1.8, avail_gib=5.0)
    ):
        with pytest.raises(SystemExit) as exc_info:
            bi.main(["--lengths", "1000", "--repeats", "2", "--warmup", "0", "--output", str(out_file)])

    assert exc_info.value.code == 1
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["status"] == "failed_validation"
    assert report["validation_passed"] is False
    assert len(report["validation_errors"]) >= 1


def test_run_benchmark_stops_between_warmup_and_timed_repeats(tmp_path: Path):
    out_file = tmp_path / "bench_ram_stop.json"
    state = {"low_ram": False}

    def predict_then_pressure(text: str):
        state["low_ram"] = True
        return _make_valid_payload(text)

    predict_mock = MagicMock(side_effect=predict_then_pressure)
    fake_mods = _make_fake_ml_modules(predict_mock, local_exists=True)

    def scripted_memory():
        if state["low_ram"]:
            return _make_memory_snapshot(rss_gib=2.0, peak_rss_gib=2.0, avail_gib=0.5)
        return _make_memory_snapshot(rss_gib=1.5, peak_rss_gib=1.8, avail_gib=5.0)

    with patch.dict(sys.modules, fake_mods), patch.object(
        bi, "_read_memory_info_bytes", side_effect=scripted_memory
    ):
        with pytest.raises(SystemExit) as exc_info:
            bi.main(["--lengths", "1000", "--repeats", "2", "--warmup", "1", "--output", str(out_file)])

    assert exc_info.value.code == 2
    report = json.loads(out_file.read_text(encoding="utf-8"))
    assert report["status"] == "stopped_early_ram_limit"
    assert report["stopped_early"] is True
    assert "after warmup" in report["stop_reason"].lower()
    assert predict_mock.call_count == 1
