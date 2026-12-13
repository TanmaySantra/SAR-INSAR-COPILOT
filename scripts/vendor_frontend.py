"""Pre-download MapLibre GL JS & deck.gl assets into frontend/vendor/ for air-gapped UI."""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

VENDOR_ASSETS = {
    "maplibre-gl.css": "https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.css",
    "maplibre-gl.js": "https://unpkg.com/maplibre-gl@4.7.1/dist/maplibre-gl.js",
    "deck.min.js": "https://unpkg.com/deck.gl@9.0.32/dist.min.js",
}


def vendor_frontend_assets(vendor_dir: Path = Path("frontend/vendor")) -> list[Path]:
    """Download pinned frontend libraries for offline/air-gapped hosting."""
    vendor_dir.mkdir(parents=True, exist_ok=True)
    saved: list[Path] = []
    for filename, url in VENDOR_ASSETS.items():
        dest = vendor_dir / filename
        urlretrieve(url, dest)  # noqa: S310
        saved.append(dest)
    return saved


if __name__ == "__main__":
    paths = vendor_frontend_assets()
    for p in paths:
        print(f"Vendored {p} ({p.stat().st_size} bytes)")
