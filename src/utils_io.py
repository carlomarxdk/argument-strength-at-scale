import json
import platform
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

from omegaconf import DictConfig, OmegaConf


@dataclass
class RunManifest:
    # identity
    model: str
    backend: str
    dataset: str
    split: str
    # stats
    n_pairs: int
    n_null_samples: int
    n_scoring_calls: int
    # provenance
    completed_at: str  # ISO-8601 UTC
    config_hash: str
    config: dict  # full resolved config snapshot
    host: str


def write_manifest(
    tsv_path: Path,
    cfg: DictConfig,
    n_pairs: int,
    n_null_samples: int,
    split: str,
    cfg_hash: str,
) -> None:
    """Write (or overwrite) a JSON manifest sidecar next to ``tsv_path``."""
    manifest = RunManifest(
        model=cfg.model.name,
        backend=cfg.backend,
        dataset=cfg.dataset.name,
        split=split,
        n_pairs=n_pairs,
        n_null_samples=n_null_samples,
        n_scoring_calls=n_pairs * (2 + n_null_samples),
        completed_at=datetime.now(UTC).isoformat(),
        config_hash=cfg_hash,
        config=OmegaConf.to_container(cfg, resolve=True),  # type: ignore[arg-type]
        host=platform.node(),
    )

    manifest_path = tsv_path.with_suffix(".manifest.json")
    manifest_path.write_text(
        json.dumps(asdict(manifest), indent=2),
        encoding="utf-8",
    )
