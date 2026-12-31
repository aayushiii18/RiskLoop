"""Model Loader Module for RiskLoop Inference.

SRD Traceability: FR-21, FR-22, FR-26, FR-37
"""

import hashlib
import torch
from pathlib import Path
from typing import Dict, Any, Optional, Union
from riskloop.models.single_task import SingleTaskModel

HF_REPO_ID = "aayushiii18/riskloop-representative-checkpoints"
HF_REVISION = "def64f6384ce366b08c6b318dcf149837cb30abb"

REPRESENTATIVE_RUN_MAPPING: Dict[str, Dict[str, Any]] = {
    "Cap On Liability": {
        "run_id": 3,
        "run_name": "run_03",
        "condition": "Condition_A",
        "seed": 44,
        "default_rel_path": "reports/experiments/run_03/best_model.pt",
        "alt_rel_path": "reports/reproductions/phase5b_reproduction_v2/run_03/best_model.pt",
        "remote_filename": "run_03_best_model.pt",
        "expected_size_bytes": 438001498,
        "expected_sha256": "8689ef00a0718713f4ae8bdf8b48d3441b5d9a2ccd13ae322185862551c6f674",
    },
    "Anti-Assignment": {
        "run_id": 4,
        "run_name": "run_04",
        "condition": "Condition_A",
        "seed": 42,
        "default_rel_path": "reports/experiments/run_04/best_model.pt",
        "alt_rel_path": "reports/reproductions/phase5b_reproduction_v2/run_04/best_model.pt",
        "remote_filename": "run_04_best_model.pt",
        "expected_size_bytes": 438001498,
        "expected_sha256": "ea6a75254798342e0cc3925dd8adca1ba9b5bb60c6a631ddf14057748c01947c",
    },
    "Termination For Convenience": {
        "run_id": 7,
        "run_name": "run_07",
        "condition": "Condition_A",
        "seed": 42,
        "default_rel_path": "reports/experiments/run_07/best_model.pt",
        "alt_rel_path": "reports/reproductions/phase5b_reproduction_v2/run_07/best_model.pt",
        "remote_filename": "run_07_best_model.pt",
        "expected_size_bytes": 438001498,
        "expected_sha256": "a8a28902ef3dbc28e706135e8599f01cfa8c0e9c4c05cc081818e3027deda119",
    },
}


def compute_file_sha256(file_path: Path, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase SHA-256 hex digest of a file."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            hasher.update(chunk)
    return hasher.hexdigest()


def verify_checkpoint_integrity(
    file_path: Path,
    expected_size_bytes: int,
    expected_sha256: str,
    label: str = "checkpoint",
) -> None:
    """Verify byte size and SHA-256 digest of a checkpoint file."""
    actual_size = file_path.stat().st_size
    if actual_size != expected_size_bytes:
        raise RuntimeError(
            f"Integrity check failed for {label} ({file_path}): "
            f"expected size {expected_size_bytes} bytes, got {actual_size} bytes. "
            f"Remove the cached file and retry download, or provide a valid local checkpoint via --checkpoint_dir."
        )

    actual_sha256 = compute_file_sha256(file_path)
    if actual_sha256.lower() != expected_sha256.lower():
        raise RuntimeError(
            f"Integrity check failed for {label} ({file_path}): "
            f"expected SHA-256 {expected_sha256}, got {actual_sha256}. "
            f"Remove the cached file and retry download, or provide a valid local checkpoint via --checkpoint_dir."
        )


class ModelLoader:
    """Loader abstraction for resolving and loading RiskLoop model checkpoints."""

    def __init__(
        self,
        base_dir: Optional[Union[str, Path]] = None,
        checkpoint_overrides: Optional[Dict[str, Union[str, Path]]] = None,
        model_name: str = "nlpaueb/legal-bert-base-uncased",
        device: Optional[Union[str, torch.device]] = None,
        hf_repo_id: str = HF_REPO_ID,
        hf_revision: str = HF_REVISION,
    ):
        self.base_dir = Path(base_dir).resolve() if base_dir else Path.cwd()
        self.checkpoint_overrides = checkpoint_overrides or {}
        self.model_name = model_name
        self.hf_repo_id = hf_repo_id
        self.hf_revision = hf_revision

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        elif isinstance(device, str):
            self.device = torch.device(device)
        else:
            self.device = device

    def _download_remote_checkpoint(self, task_name: str) -> Path:
        """Lazily download and verify a task checkpoint from Hugging Face Hub."""
        info = REPRESENTATIVE_RUN_MAPPING[task_name]
        filename = info["remote_filename"]

        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise RuntimeError(
                f"Cannot download checkpoint '{filename}' for task '{task_name}' because "
                f"'huggingface_hub' is not installed. Install ML dependencies with "
                f"`pip install \"riskloop[ml]\"` or supply a local checkpoint via --checkpoint_dir."
            ) from exc

        try:
            downloaded_path = hf_hub_download(
                repo_id=self.hf_repo_id,
                filename=filename,
                revision=self.hf_revision,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download checkpoint '{filename}' for task '{task_name}' "
                f"from Hugging Face repo '{self.hf_repo_id}' at revision '{self.hf_revision}': {exc}. "
                f"Verify network connectivity and Hugging Face access, or supply a local checkpoint via --checkpoint_dir."
            ) from exc

        ckpt_path = Path(downloaded_path).resolve()
        if not ckpt_path.exists():
            raise RuntimeError(
                f"Downloaded checkpoint path does not exist for task '{task_name}': {ckpt_path}"
            )

        verify_checkpoint_integrity(
            ckpt_path,
            expected_size_bytes=info["expected_size_bytes"],
            expected_sha256=info["expected_sha256"],
            label=f"{task_name} ({filename})",
        )
        return ckpt_path

    def resolve_checkpoint_path(self, task_name: str, allow_remote: bool = False) -> Optional[Path]:
        """Resolve checkpoint path for a given task.

        Priority:
          1. Explicit local override
          2. Canonical local checkpoint path
          3. Local reproduction fallback path
          4. Hugging Face remote fallback (only when allow_remote=True)
        """
        if task_name in self.checkpoint_overrides:
            override_p = Path(self.checkpoint_overrides[task_name])
            if override_p.exists():
                return override_p.resolve()

        if task_name not in REPRESENTATIVE_RUN_MAPPING:
            return None

        info = REPRESENTATIVE_RUN_MAPPING[task_name]

        # Check primary canonical local directory
        primary_path = self.base_dir / info["default_rel_path"]
        if primary_path.exists():
            return primary_path.resolve()

        # Check secondary local reproduction directory
        alt_path = self.base_dir / info["alt_rel_path"]
        if alt_path.exists():
            return alt_path.resolve()

        if allow_remote:
            return self._download_remote_checkpoint(task_name)

        return None

    def load_model_for_task(
        self,
        task_name: str,
        checkpoint_path: Optional[Union[str, Path]] = None,
        pretrained: bool = True,
    ) -> SingleTaskModel:
        """Instantiate SingleTaskModel architecture and load trained checkpoint weights."""
        if task_name not in REPRESENTATIVE_RUN_MAPPING:
            raise ValueError(
                f"Unsupported task '{task_name}'. Supported tasks: {list(REPRESENTATIVE_RUN_MAPPING.keys())}"
            )

        if checkpoint_path is not None:
            ckpt_p = Path(checkpoint_path).resolve()
            if not ckpt_p.exists():
                raise FileNotFoundError(
                    f"Explicit checkpoint file for task '{task_name}' not found: {ckpt_p}"
                )
        else:
            ckpt_p = self.resolve_checkpoint_path(task_name, allow_remote=True)
            if ckpt_p is None or not ckpt_p.exists():
                info = REPRESENTATIVE_RUN_MAPPING[task_name]
                raise FileNotFoundError(
                    f"No checkpoint could be resolved for task '{task_name}' "
                    f"(expected local override, '{info['default_rel_path']}', '{info['alt_rel_path']}', "
                    f"or remote '{self.hf_repo_id}/{info['remote_filename']}@{self.hf_revision}')."
                )

        model = SingleTaskModel(
            model_name=self.model_name,
            dropout_prob=0.1,
            pretrained=pretrained,
        )

        try:
            state_dict = torch.load(ckpt_p, map_location="cpu", weights_only=True)
            if isinstance(state_dict, dict) and "model_state" in state_dict:
                state_dict = state_dict["model_state"]
            model.load_state_dict(state_dict, strict=True)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load checkpoint weights for task '{task_name}' from '{ckpt_p}': {exc}. "
                f"Verify the checkpoint file matches SingleTaskModel ({self.model_name})."
            ) from exc

        model.to(self.device)
        model.eval()
        return model
