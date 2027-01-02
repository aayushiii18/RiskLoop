"""Reusable CPU Inference Benchmark Script for RiskLoop.

Measures checkpoint resolution (separating cold download from cached lookup),
predictor initialization, per-task model loading, warm inference latency across
gradually increasing synthetic contract lengths, peak process RAM, and
cross-repetition prediction consistency.

All generated inputs are synthetic, non-confidential contract text within the
application safety limit (50,000 characters). Execution is explicitly pinned to CPU.

Usage:
  python scripts/benchmark_inference.py --help
  python scripts/benchmark_inference.py --dry-run
  python scripts/benchmark_inference.py --lengths 1000,5000,15000,30000,50000 --repeats 3 --output reports/deployment/benchmark_cpu.json
  HF_HUB_OFFLINE=1 python scripts/benchmark_inference.py --lengths 600,5000 --repeats 5
"""

import argparse
import datetime
import json
import math
import os
import platform
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

# Add src/ to PYTHONPATH
REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT / "src"))

# Application safety limit (matches app.py MAX_CONTRACT_CHARS; not measured model capacity)
MAX_CONTRACT_CHARS = 50_000
EXPECTED_TASKS = (
    "Cap On Liability",
    "Anti-Assignment",
    "Termination For Convenience",
)
REQUIRED_TASK_FIELDS = (
    "task",
    "detected",
    "model_score",
    "best_chunk_index",
    "character_start",
    "character_end",
    "predicted_text",
    "model",
    "seed",
)
CORE_SYNTHETIC_CLAUSES = (
    "SYNTHETIC MASTER SERVICES AGREEMENT (NON-CONFIDENTIAL BENCHMARK TEXT)\n\n"
    "1. DEFINITIONS AND SCOPE\n"
    "This synthetic agreement establishes non-confidential benchmark terms between Party A and "
    "Party B solely for evaluating automated contract clause detection software.\n\n"
    "2. LIMITATION OF LIABILITY\n"
    "The aggregate liability of either party under this Agreement shall not exceed the total fees "
    "paid by the customer during the preceding twelve (12) months.\n\n"
    "3. ANTI-ASSIGNMENT\n"
    "Neither party may assign or transfer this Agreement without the prior written consent of the "
    "other party.\n\n"
    "4. TERMINATION FOR CONVENIENCE\n"
    "Either party may terminate this Agreement without cause by providing thirty (30) days prior "
    "written notice to the other party.\n\n"
)
MIN_SYNTHETIC_CONTRACT_CHARS = len(CORE_SYNTHETIC_CLAUSES)
DEFAULT_LENGTHS = "1000,5000,15000,30000,50000"
DEFAULT_MIN_AVAILABLE_RAM_GIB = 3.0
DEFAULT_REPEATS = 3
DEFAULT_WARMUP = 1

_BYTES_PER_MIB = 1024 ** 2
_BYTES_PER_GIB = 1024 ** 3


def _read_memory_info_bytes() -> Dict[str, Optional[int]]:
    """Read current RSS, peak RSS (if available), total RAM, and available RAM in bytes.

    Uses psutil when installed, with standard-library fallbacks for Linux/POSIX.
    """
    rss: Optional[int] = None
    peak_rss: Optional[int] = None
    total_ram: Optional[int] = None
    avail_ram: Optional[int] = None

    try:
        import psutil  # type: ignore

        proc = psutil.Process(os.getpid())
        mem = proc.memory_info()
        rss = int(mem.rss)
        peak_rss = int(getattr(mem, "peak_wset", rss))
        vm = psutil.virtual_memory()
        total_ram = int(vm.total)
        avail_ram = int(vm.available)
    except ImportError:
        pass

    # POSIX high-water mark fallback (Linux ru_maxrss is KiB; macOS is bytes)
    if os.name == "posix":
        try:
            import resource

            ru_max = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            posix_peak = int(ru_max if sys.platform == "darwin" else ru_max * 1024)
            peak_rss = max(peak_rss, posix_peak) if peak_rss is not None else posix_peak
        except Exception:
            pass

        if rss is None or avail_ram is None or total_ram is None:
            try:
                status_text = Path("/proc/self/status").read_text(encoding="utf-8")
                for line in status_text.splitlines():
                    if line.startswith("VmRSS:") and rss is None:
                        rss = int(line.split()[1]) * 1024
                    elif line.startswith("VmHWM:") and peak_rss is None:
                        peak_rss = int(line.split()[1]) * 1024
            except Exception:
                pass
            try:
                meminfo_text = Path("/proc/meminfo").read_text(encoding="utf-8")
                for line in meminfo_text.splitlines():
                    if line.startswith("MemTotal:") and total_ram is None:
                        total_ram = int(line.split()[1]) * 1024
                    elif line.startswith("MemAvailable:") and avail_ram is None:
                        avail_ram = int(line.split()[1]) * 1024
            except Exception:
                pass

    return {
        "rss_bytes": rss,
        "peak_rss_bytes": peak_rss,
        "total_ram_bytes": total_ram,
        "available_ram_bytes": avail_ram,
    }


def _bytes_to_mib(val: Optional[int]) -> Optional[float]:
    return round(val / _BYTES_PER_MIB, 2) if val is not None else None


def _bytes_to_gib(val: Optional[int]) -> Optional[float]:
    return round(val / _BYTES_PER_GIB, 4) if val is not None else None


def _get_git_sha() -> str:
    """Return current repository Git HEAD SHA, or 'unknown' if unavailable."""
    try:
        res = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=str(REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=5,
        )
        if res.returncode == 0:
            return res.stdout.strip()
    except Exception:
        pass
    return "unknown"


def _get_package_version(dist_name: str) -> str:
    """Return installed distribution version string without importing heavy modules."""
    try:
        from importlib.metadata import version

        return version(dist_name)
    except Exception:
        return "not_installed"


def _collect_environment_metadata() -> Dict[str, Any]:
    """Collect hardware, OS, Python, package versions, and Git SHA metadata."""
    mem = _read_memory_info_bytes()
    return {
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "git_sha": _get_git_sha(),
        "platform": platform.platform(),
        "system": platform.system(),
        "machine": platform.machine(),
        "processor": platform.processor() or "unknown",
        "cpu_logical_cores": os.cpu_count(),
        "total_ram_gib": _bytes_to_gib(mem["total_ram_bytes"]),
        "available_ram_gib": _bytes_to_gib(mem["available_ram_bytes"]),
        "python": platform.python_version(),
        "packages": {
            "torch": _get_package_version("torch"),
            "transformers": _get_package_version("transformers"),
            "huggingface_hub": _get_package_version("huggingface_hub"),
            "numpy": _get_package_version("numpy"),
            "streamlit": _get_package_version("streamlit"),
            "psutil": _get_package_version("psutil"),
        },
        "hf_hub_offline": os.environ.get("HF_HUB_OFFLINE", ""),
    }


def _parse_lengths(raw: str) -> List[int]:
    """Parse and validate comma-separated positive contract lengths sorted ascending."""
    values: List[int] = []
    for token in raw.split(","):
        tok = token.strip()
        if not tok:
            continue
        val = int(tok)
        if val <= 0:
            raise ValueError(f"Contract length must be positive, got {val}.")
        if val < MIN_SYNTHETIC_CONTRACT_CHARS:
            raise ValueError(
                f"Contract length {val:,} is below the minimum {MIN_SYNTHETIC_CONTRACT_CHARS:,} characters "
                f"required to include all three complete synthetic target clauses."
            )
        if val > MAX_CONTRACT_CHARS:
            raise ValueError(
                f"Contract length {val:,} exceeds application limit of {MAX_CONTRACT_CHARS:,} characters."
            )
        values.append(val)
    if not values:
        raise ValueError("Must specify at least one valid contract length.")
    return sorted(set(values))


def build_synthetic_contract(target_chars: int) -> str:
    """Build a deterministic, non-confidential synthetic contract of exact length target_chars.

    Always contains all three complete synthetic target clauses (Limitation of Liability,
    Anti-Assignment, and Termination for Convenience) surrounded by neutral boilerplate.
    """
    if target_chars < MIN_SYNTHETIC_CONTRACT_CHARS:
        raise ValueError(
            f"target_chars ({target_chars:,}) must be >= {MIN_SYNTHETIC_CONTRACT_CHARS:,} "
            f"to include all three complete synthetic target clauses."
        )
    if target_chars > MAX_CONTRACT_CHARS:
        raise ValueError(
            f"target_chars ({target_chars:,}) exceeds application limit of {MAX_CONTRACT_CHARS:,} characters."
        )

    filler_paragraph = (
        "5. GENERAL PROVISIONS AND OPERATIONAL TERMS\n"
        "Each party shall maintain standard administrative records, communicate scheduled maintenance "
        "windows in writing, comply with applicable commercial regulations, and perform obligations "
        "in a diligent and workmanlike manner throughout the active term of this synthetic document. "
        "All notices under these placeholder terms shall be delivered to the designated contact.\n\n"
    )

    if target_chars == MIN_SYNTHETIC_CONTRACT_CHARS:
        return CORE_SYNTHETIC_CLAUSES

    chunks = [CORE_SYNTHETIC_CLAUSES]
    current_len = MIN_SYNTHETIC_CONTRACT_CHARS
    section_idx = 6
    while current_len < target_chars:
        para = filler_paragraph.replace("5. GENERAL PROVISIONS", f"{section_idx}. GENERAL PROVISIONS", 1)
        chunks.append(para)
        current_len += len(para)
        section_idx += 1

    return "".join(chunks)[:target_chars]


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value: Any) -> bool:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return False
    return math.isfinite(float(value))


def _check_prediction_consistency(
    contract_text: str,
    runs: List[Dict[str, Any]],
    expected_tasks: Tuple[str, ...] = EXPECTED_TASKS,
) -> Dict[str, Any]:
    """Validate prediction schema, finite scores, offsets, and cross-repetition consistency."""
    if not runs:
        return {
            "passed": False,
            "all_repeats_identical": False,
            "mismatched_repeats": [],
            "offset_and_schema_checks_passed": False,
            "errors": ["No prediction runs were recorded."],
        }

    expected_task_set = set(expected_tasks)
    baseline = runs[0]
    all_identical = True
    mismatched_repeats: List[int] = []
    schema_checks_passed = True
    errors: List[str] = []

    for rep_idx, payload in enumerate(runs):
        prefix = f"rep={rep_idx}"
        if not isinstance(payload, dict):
            schema_checks_passed = False
            errors.append(f"{prefix}: payload must be a dict.")
            continue

        contract_len = payload.get("contract_length_chars")
        num_chunks = payload.get("num_chunks")
        model_version = payload.get("model_version")
        tasks = payload.get("tasks")

        if not _is_int(contract_len) or contract_len != len(contract_text):
            schema_checks_passed = False
            errors.append(
                f"{prefix}: invalid contract_length_chars={contract_len!r} (expected {len(contract_text)})."
            )
        if not _is_int(num_chunks) or num_chunks < 1:
            schema_checks_passed = False
            errors.append(f"{prefix}: invalid num_chunks={num_chunks!r} (expected int >= 1).")
        if not isinstance(model_version, str) or not model_version.strip():
            schema_checks_passed = False
            errors.append(f"{prefix}: missing or invalid model_version.")
        if not isinstance(tasks, dict):
            schema_checks_passed = False
            errors.append(f"{prefix}: missing or invalid tasks dict.")
            continue

        actual_task_set = set(tasks.keys())
        if actual_task_set != expected_task_set:
            schema_checks_passed = False
            missing = sorted(expected_task_set - actual_task_set)
            extra = sorted(actual_task_set - expected_task_set)
            errors.append(
                f"{prefix}: task set mismatch (missing={missing}, extra={extra})."
            )

        if rep_idx > 0 and isinstance(baseline, dict):
            if (
                tasks != baseline.get("tasks")
                or contract_len != baseline.get("contract_length_chars")
                or num_chunks != baseline.get("num_chunks")
            ):
                all_identical = False
                mismatched_repeats.append(rep_idx)
                errors.append(f"{prefix}: prediction differs from repetition 0.")

        valid_num_chunks = num_chunks if (_is_int(num_chunks) and num_chunks >= 1) else None
        for task_name in expected_tasks:
            if task_name not in tasks:
                continue
            task_res = tasks[task_name]
            t_prefix = f"{prefix}:{task_name}"
            if not isinstance(task_res, dict):
                schema_checks_passed = False
                errors.append(f"{t_prefix}: task result must be a dict.")
                continue

            missing_fields = [f for f in REQUIRED_TASK_FIELDS if f not in task_res]
            if missing_fields:
                schema_checks_passed = False
                errors.append(f"{t_prefix}: missing required fields {missing_fields}.")

            if task_res.get("task") != task_name:
                schema_checks_passed = False
                errors.append(f"{t_prefix}: task field {task_res.get('task')!r} != {task_name!r}.")

            detected = task_res.get("detected")
            if not isinstance(detected, bool):
                schema_checks_passed = False
                errors.append(f"{t_prefix}: detected must be bool, got {detected!r}.")

            model_score = task_res.get("model_score")
            if not _is_finite_number(model_score):
                schema_checks_passed = False
                errors.append(f"{t_prefix}: model_score must be a finite number, got {model_score!r}.")

            best_chunk_idx = task_res.get("best_chunk_index")
            if not _is_int(best_chunk_idx) or best_chunk_idx < 0 or (
                valid_num_chunks is not None and best_chunk_idx >= valid_num_chunks
            ):
                schema_checks_passed = False
                errors.append(
                    f"{t_prefix}: invalid best_chunk_index={best_chunk_idx!r} "
                    f"(num_chunks={valid_num_chunks!r})."
                )

            c_s = task_res.get("character_start")
            c_e = task_res.get("character_end")
            pred_text = task_res.get("predicted_text")

            if detected is True:
                if (
                    not _is_int(c_s)
                    or not _is_int(c_e)
                    or not isinstance(pred_text, str)
                    or not (0 <= c_s < c_e <= len(contract_text))
                    or contract_text[c_s:c_e] != pred_text
                ):
                    schema_checks_passed = False
                    errors.append(f"{t_prefix}: invalid evidence offsets or mismatched predicted_text.")
            elif detected is False:
                if c_s is not None or c_e is not None or pred_text is not None:
                    schema_checks_passed = False
                    errors.append(f"{t_prefix}: unexpected non-null evidence fields on negative prediction.")

    passed = all_identical and schema_checks_passed
    return {
        "passed": passed,
        "all_repeats_identical": all_identical,
        "mismatched_repeats": mismatched_repeats,
        "offset_and_schema_checks_passed": schema_checks_passed,
        "errors": errors,
    }


def _check_ram_gate(
    min_available_gib: float,
    max_rss_gib: Optional[float] = None,
) -> Tuple[bool, Optional[str], Dict[str, Optional[int]]]:
    """Boundary check for available RAM and current RSS (not guaranteed OOM protection)."""
    mem = _read_memory_info_bytes()
    avail = mem["available_ram_bytes"]
    rss = mem["rss_bytes"]

    if min_available_gib > 0 and avail is None:
        return (
            False,
            f"Available system RAM measurement is unavailable; cannot enforce threshold ({min_available_gib:.2f} GiB).",
            mem,
        )
    if max_rss_gib is not None and rss is None:
        return (
            False,
            f"Process RSS measurement is unavailable; cannot enforce max threshold ({max_rss_gib:.2f} GiB).",
            mem,
        )
    if avail is not None and (avail / _BYTES_PER_GIB) < min_available_gib:
        return (
            False,
            f"Available RAM ({avail / _BYTES_PER_GIB:.2f} GiB) is below safety threshold ({min_available_gib:.2f} GiB).",
            mem,
        )
    if max_rss_gib is not None and rss is not None and (rss / _BYTES_PER_GIB) > max_rss_gib:
        return (
            False,
            f"Process RSS ({rss / _BYTES_PER_GIB:.2f} GiB) exceeded max threshold ({max_rss_gib:.2f} GiB).",
            mem,
        )
    return True, None, mem


def _build_dry_run_report(args: argparse.Namespace, lengths: List[int]) -> Dict[str, Any]:
    """Build lightweight plan/preflight report without importing torch or loading models."""
    env = _collect_environment_metadata()
    ok, reason, _ = _check_ram_gate(args.min_available_ram_gib, args.max_rss_gib)
    return {
        "mode": "dry_run",
        "device": "cpu",
        "min_contract_chars": MIN_SYNTHETIC_CONTRACT_CHARS,
        "max_contract_chars": MAX_CONTRACT_CHARS,
        "planned_lengths_chars": lengths,
        "warmup_runs_per_length": args.warmup,
        "repeats_per_length": args.repeats,
        "min_available_ram_gib": args.min_available_ram_gib,
        "max_rss_gib": args.max_rss_gib,
        "ram_gate_passed": ok,
        "ram_gate_reason": reason,
        "ram_gate_note": "Resource checks are boundary checks between phases/iterations, not guaranteed OOM protection.",
        "checkpoint_dir": args.checkpoint_dir,
        "environment": env,
        "memory_units": {
            "ram_summary_fields": "GiB (1024^3 bytes)",
            "process_rss_fields": "MiB (1024^2 bytes)",
        },
        "note": "Dry run did not import torch/transformers/huggingface_hub, download checkpoints, or execute inference.",
    }


def run_benchmark(args: argparse.Namespace, lengths: List[int]) -> Tuple[Dict[str, Any], int]:
    """Execute explicit CPU benchmark and return (report_dict, exit_code)."""
    env = _collect_environment_metadata()
    ok, reason, start_mem = _check_ram_gate(args.min_available_ram_gib, args.max_rss_gib)
    if not ok:
        return (
            {
                "status": "aborted_precheck",
                "stopped_early": True,
                "stop_reason": reason,
                "device": "cpu",
                "environment": env,
                "memory_units": {
                    "ram_summary_fields": "GiB (1024^3 bytes)",
                    "process_rss_fields": "MiB (1024^2 bytes)",
                },
            },
            2,
        )

    # Lazy imports keep --help and --dry-run ultra-lightweight
    import torch
    from riskloop.inference.loader import (
        HF_REPO_ID,
        HF_REVISION,
        ModelLoader,
        REPRESENTATIVE_RUN_MAPPING,
    )
    from riskloop.inference.predictor import RiskLoopPredictor

    # Force explicit CPU execution
    device = torch.device("cpu")
    loader = ModelLoader(base_dir=args.checkpoint_dir, device=device)

    report: Dict[str, Any] = {
        "status": "completed",
        "stopped_early": False,
        "stop_reason": None,
        "validation_passed": True,
        "validation_errors": [],
        "device": "cpu",
        "configured_hf_repo_id": HF_REPO_ID,
        "configured_hf_revision": HF_REVISION,
        "checkpoint_dir": args.checkpoint_dir,
        "min_contract_chars": MIN_SYNTHETIC_CONTRACT_CHARS,
        "warmup_runs_per_length": args.warmup,
        "repeats_per_length": args.repeats,
        "min_available_ram_gib": args.min_available_ram_gib,
        "max_rss_gib": args.max_rss_gib,
        "memory_units": {
            "ram_summary_fields": "GiB (1024^3 bytes)",
            "process_rss_fields": "MiB (1024^2 bytes)",
            "cumulative_process_peak_rss_definition": (
                "Cumulative process high-water mark up to this point (ru_maxrss on POSIX / peak_wset on Windows), "
                "or max sampled RSS if unavailable. NOT isolated per-contract peak memory."
            ),
            "ram_gate_note": "Resource checks are boundary checks between phases/iterations, not guaranteed OOM protection.",
        },
        "environment": env,
        "rss_start_mib": _bytes_to_mib(start_mem["rss_bytes"]),
        "checkpoint_resolution": {},
        "predictor_initialization": {},
        "model_loading": {},
        "benchmarks": [],
        "limitations": [
            "Synthetic non-confidential contract text only; not an accuracy evaluation.",
            "Single-process sequential CPU execution; no concurrent user load testing.",
            "All three SingleTaskModel instances remain cached in memory after loading.",
            "Resource checks are boundary checks between phases/iterations, not guaranteed OOM protection.",
            "local_path_before_resolve only checks local paths under base_dir; it does not imply HF cache availability.",
            "Configured HF repo/revision apply only to Hugging Face fallback resolution; local checkpoint paths are not verified against the pinned HF revision unless explicitly hashed.",
            "Phase A resolves HF checkpoints with SHA-256 verification; Phase C uses RiskLoopPredictor's separate ModelLoader instance, which repeats HF cache lookup and SHA-256 verification.",
            "cumulative_process_peak_rss_mib is the cumulative process high-water mark, not isolated per-contract peak memory.",
        ],
    }

    peak_rss_seen = start_mem["peak_rss_bytes"] or start_mem["rss_bytes"] or 0

    def _track_peak(mem_snapshot: Dict[str, Optional[int]]) -> None:
        nonlocal peak_rss_seen
        for key in ("rss_bytes", "peak_rss_bytes"):
            val = mem_snapshot.get(key)
            if val is not None and val > peak_rss_seen:
                peak_rss_seen = val

    def _check_hf_cache(filename: str) -> Optional[bool]:
        try:
            from huggingface_hub import try_to_load_from_cache

            cached = try_to_load_from_cache(
                repo_id=HF_REPO_ID,
                filename=filename,
                revision=HF_REVISION,
            )
            return isinstance(cached, str) and Path(cached).exists()
        except Exception:
            return None

    # Phase A: Resolve checkpoints separately to distinguish local paths, HF cache, and cold download
    t_res_total_start = time.perf_counter()
    for task_name, task_info in REPRESENTATIVE_RUN_MAPPING.items():
        had_local_path = loader.resolve_checkpoint_path(task_name, allow_remote=False) is not None
        hf_cache_hit = None if had_local_path else _check_hf_cache(task_info["remote_filename"])
        t0 = time.perf_counter()
        resolved = loader.resolve_checkpoint_path(task_name, allow_remote=True)
        elapsed = time.perf_counter() - t0
        mem_now = _read_memory_info_bytes()
        _track_peak(mem_now)
        report["checkpoint_resolution"][task_name] = {
            "resolved_path": str(resolved) if resolved else None,
            "resolution_source": "local_path" if had_local_path else "huggingface_hub",
            "local_path_before_resolve": had_local_path,
            "hf_cache_before_resolve": hf_cache_hit,
            "integrity_verified_by_loader": not had_local_path,
            "elapsed_seconds": round(elapsed, 6),
            "rss_after_mib": _bytes_to_mib(mem_now["rss_bytes"]),
        }
    report["checkpoint_resolution_total_seconds"] = round(time.perf_counter() - t_res_total_start, 6)

    # Phase B: Initialize predictor (tokenizer + loader setup; no model weights loaded yet)
    t_init = time.perf_counter()
    predictor = RiskLoopPredictor(
        base_dir=args.checkpoint_dir,
        device=device,
        pretrained=True,
    )
    init_elapsed = time.perf_counter() - t_init
    mem_init = _read_memory_info_bytes()
    _track_peak(mem_init)
    report["predictor_initialization"] = {
        "elapsed_seconds": round(init_elapsed, 6),
        "rss_after_mib": _bytes_to_mib(mem_init["rss_bytes"]),
    }

    # Phase C: Sequentially load each task model on CPU (with RAM gate between loads)
    t_load_total_start = time.perf_counter()
    for task_name in REPRESENTATIVE_RUN_MAPPING:
        ok, reason, _ = _check_ram_gate(args.min_available_ram_gib, args.max_rss_gib)
        if not ok:
            report["status"] = "stopped_early_ram_limit"
            report["stopped_early"] = True
            report["stop_reason"] = f"Before loading '{task_name}': {reason}"
            report["cumulative_peak_rss_mib"] = _bytes_to_mib(peak_rss_seen)
            return report, 2

        mem_before = _read_memory_info_bytes()
        t0 = time.perf_counter()
        predictor.get_task_model(task_name)
        elapsed = time.perf_counter() - t0
        mem_after = _read_memory_info_bytes()
        _track_peak(mem_after)
        delta_mib = (
            _bytes_to_mib(mem_after["rss_bytes"] - mem_before["rss_bytes"])
            if mem_after["rss_bytes"] is not None and mem_before["rss_bytes"] is not None
            else None
        )
        report["model_loading"][task_name] = {
            "elapsed_seconds": round(elapsed, 6),
            "rss_before_mib": _bytes_to_mib(mem_before["rss_bytes"]),
            "rss_after_mib": _bytes_to_mib(mem_after["rss_bytes"]),
            "rss_delta_mib": delta_mib,
        }
    report["model_loading_total_seconds"] = round(time.perf_counter() - t_load_total_start, 6)

    # Phase D: Warm inference across ascending synthetic contract lengths
    for target_len in lengths:
        ok, reason, mem_case_start = _check_ram_gate(args.min_available_ram_gib, args.max_rss_gib)
        if not ok:
            report["status"] = "stopped_early_ram_limit"
            report["stopped_early"] = True
            report["stop_reason"] = f"Before contract length {target_len}: {reason}"
            break

        contract_text = build_synthetic_contract(target_len)

        for warmup_idx in range(args.warmup):
            _ = predictor.predict(contract_text)
            _track_peak(_read_memory_info_bytes())
            if warmup_idx < args.warmup - 1:
                ok, reason, _ = _check_ram_gate(args.min_available_ram_gib, args.max_rss_gib)
                if not ok:
                    report["status"] = "stopped_early_ram_limit"
                    report["stopped_early"] = True
                    report["stop_reason"] = f"During warmup for length {target_len}: {reason}"
                    break

        if report["stopped_early"]:
            break

        # Boundary RAM check between warmup and timed repetitions
        if args.warmup > 0:
            ok, reason, _ = _check_ram_gate(args.min_available_ram_gib, args.max_rss_gib)
            if not ok:
                report["status"] = "stopped_early_ram_limit"
                report["stopped_early"] = True
                report["stop_reason"] = f"After warmup before timed runs for length {target_len}: {reason}"
                break

        latencies: List[float] = []
        run_payloads: List[Dict[str, Any]] = []
        case_cumulative_peak = mem_case_start["peak_rss_bytes"] or mem_case_start["rss_bytes"] or 0

        for rep_idx in range(args.repeats):
            if rep_idx > 0:
                ok, reason, _ = _check_ram_gate(args.min_available_ram_gib, args.max_rss_gib)
                if not ok:
                    report["status"] = "stopped_early_ram_limit"
                    report["stopped_early"] = True
                    report["stop_reason"] = f"Before timed repeat {rep_idx} for length {target_len}: {reason}"
                    break

            t0 = time.perf_counter()
            payload = predictor.predict(contract_text)
            elapsed = time.perf_counter() - t0
            latencies.append(round(elapsed, 6))
            run_payloads.append(payload)
            snap = _read_memory_info_bytes()
            _track_peak(snap)
            for k in ("rss_bytes", "peak_rss_bytes"):
                if snap.get(k) is not None and snap[k] > case_cumulative_peak:
                    case_cumulative_peak = snap[k]

        if report["stopped_early"]:
            break

        consistency = _check_prediction_consistency(
            contract_text,
            run_payloads,
            expected_tasks=tuple(REPRESENTATIVE_RUN_MAPPING.keys()),
        )
        if not consistency["passed"]:
            report["validation_passed"] = False
            report["validation_errors"].extend(
                [f"length={target_len}: {err}" for err in consistency["errors"]]
            )

        sample_payload = run_payloads[0] if isinstance(run_payloads[0], dict) else {}
        sample_tasks = sample_payload.get("tasks") if isinstance(sample_payload.get("tasks"), dict) else {}
        report["benchmarks"].append(
            {
                "target_length_chars": target_len,
                "actual_length_chars": sample_payload.get("contract_length_chars"),
                "num_chunks": sample_payload.get("num_chunks"),
                "latencies_seconds": latencies,
                "mean_seconds": round(statistics.fmean(latencies), 6),
                "median_seconds": round(statistics.median(latencies), 6),
                "min_seconds": round(min(latencies), 6),
                "max_seconds": round(max(latencies), 6),
                "rss_before_mib": _bytes_to_mib(mem_case_start["rss_bytes"]),
                "cumulative_process_peak_rss_mib": _bytes_to_mib(case_cumulative_peak),
                "consistency": consistency,
                "sample_task_summary": {
                    t_name: {
                        "detected": t_val.get("detected"),
                        "model_score": t_val.get("model_score"),
                        "best_chunk_index": t_val.get("best_chunk_index"),
                    }
                    for t_name, t_val in sample_tasks.items()
                    if isinstance(t_val, dict)
                },
            }
        )

    final_mem = _read_memory_info_bytes()
    _track_peak(final_mem)
    report["rss_end_mib"] = _bytes_to_mib(final_mem["rss_bytes"])
    report["cumulative_peak_rss_mib"] = _bytes_to_mib(peak_rss_seen)

    if report["stopped_early"]:
        return report, 2
    if not report["validation_passed"]:
        report["status"] = "failed_validation"
        return report, 1
    return report, 0


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Reusable CPU inference benchmark for RiskLoop (explicit CPU, RAM boundary-checked; "
            "checks are not guaranteed OOM protection)."
        )
    )
    parser.add_argument(
        "--lengths",
        type=str,
        default=DEFAULT_LENGTHS,
        help=(
            f"Comma-separated synthetic contract lengths in chars "
            f"({MIN_SYNTHETIC_CONTRACT_CHARS:,} to {MAX_CONTRACT_CHARS:,}). Default: {DEFAULT_LENGTHS}"
        ),
    )
    parser.add_argument(
        "--repeats",
        type=int,
        default=DEFAULT_REPEATS,
        help=f"Number of timed warm-inference repetitions per length. Default: {DEFAULT_REPEATS}",
    )
    parser.add_argument(
        "--warmup",
        type=int,
        default=DEFAULT_WARMUP,
        help=f"Number of untimed warm-up calls per length. Default: {DEFAULT_WARMUP}",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Optional local base directory containing checkpoints (defaults to HF cache/remote fallback).",
    )
    parser.add_argument(
        "--min-available-ram-gib",
        type=float,
        default=DEFAULT_MIN_AVAILABLE_RAM_GIB,
        help=(
            "Minimum available system RAM (GiB, finite >= 0) checked at phase/iteration boundaries "
            f"(not guaranteed OOM protection). Default: {DEFAULT_MIN_AVAILABLE_RAM_GIB}"
        ),
    )
    parser.add_argument(
        "--max-rss-gib",
        type=float,
        default=None,
        help=(
            "Optional hard ceiling on process RSS (GiB, finite > 0) checked at phase/iteration boundaries "
            "(not guaranteed OOM protection)."
        ),
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write structured JSON benchmark output.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print environment, planned lengths, and RAM gate check without loading models or running inference.",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> None:
    args = parse_args(argv)

    try:
        lengths = _parse_lengths(args.lengths)
        if args.repeats < 1:
            raise ValueError("--repeats must be >= 1.")
        if args.warmup < 0:
            raise ValueError("--warmup must be >= 0.")
        if not math.isfinite(args.min_available_ram_gib) or args.min_available_ram_gib < 0:
            raise ValueError("--min-available-ram-gib must be a finite number >= 0.")
        if args.max_rss_gib is not None and (not math.isfinite(args.max_rss_gib) or args.max_rss_gib <= 0):
            raise ValueError("--max-rss-gib must be a finite number > 0.")
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        sys.exit(1)

    if args.dry_run:
        report = _build_dry_run_report(args, lengths)
        exit_code = 0
    else:
        try:
            report, exit_code = run_benchmark(args, lengths)
        except Exception as exc:
            print(f"ERROR: Benchmark failed: {exc}", file=sys.stderr)
            sys.exit(1)

    payload_json = json.dumps(report, indent=2)
    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(payload_json, encoding="utf-8")

    print(payload_json)
    sys.exit(exit_code)


if __name__ == "__main__":
    main()
