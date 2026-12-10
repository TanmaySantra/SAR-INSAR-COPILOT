"""Pre-fetch HuggingFace geospatial foundation model weights for air-gapped deployments."""

from __future__ import annotations

import argparse
from pathlib import Path

from sar_copilot.core.config import get_settings


def resolve_weights_target(model_id: str, weights_dir: Path | None = None) -> Path:
    """Compute local cache directory for a HuggingFace model repository."""
    base_dir = weights_dir or get_settings().models_weights_dir
    safe_name = model_id.replace("/", "--")
    return base_dir / safe_name


def download_weights(
    model_id: str,
    weights_dir: Path | None = None,
    *,
    dry_run: bool = False,
) -> Path:
    """Download model snapshot to models_weights/ for offline inference."""
    target = resolve_weights_target(model_id, weights_dir)
    if dry_run:
        return target

    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "huggingface-hub is required to download model weights. "
            "Install it with `pip install huggingface-hub`."
        ) from exc

    target.mkdir(parents=True, exist_ok=True)
    snapshot_download(repo_id=model_id, local_dir=str(target))
    return target


def main() -> None:
    """CLI entrypoint for offline model weight caching."""
    settings = get_settings()
    parser = argparse.ArgumentParser(
        description="Pre-fetch GeoAI foundation model weights for offline use."
    )
    parser.add_argument(
        "--model-id",
        default=settings.geoai_model_id,
        help="HuggingFace repository ID (default from Settings).",
    )
    parser.add_argument(
        "--target-dir",
        type=Path,
        default=settings.models_weights_dir,
        help="Base directory to store downloaded weights.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved local target path without downloading.",
    )
    args = parser.parse_args()
    out = download_weights(args.model_id, args.target_dir, dry_run=args.dry_run)
    print(f"Target weights path: {out}")


if __name__ == "__main__":
    main()
