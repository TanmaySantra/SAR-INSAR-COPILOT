"""100% Air-gapped MapLibre GL basemap style and PNG raster tile generator."""

from __future__ import annotations

import math
import struct
import zlib
from functools import lru_cache
from typing import Any

import numpy as np
from fastapi import APIRouter, Request, Response

router = APIRouter(prefix="/basemap", tags=["basemap"])


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    chunk = chunk_type + data
    return struct.pack(">I", len(data)) + chunk + struct.pack(">I", zlib.crc32(chunk) & 0xFFFFFFFF)


def _render_grid_tile_png(size: int = 256) -> bytes:
    """Render a compact dark-theme 256x256 gridded PNG tile using only Python stdlib."""
    # Dark slate tile matching --bg (#0b1120) with subtle border (#1e293b) and crosshair (#334155)
    bg = bytes((11, 17, 32))
    border = bytes((30, 41, 59))
    mid = bytes((51, 65, 85))
    center = size // 2

    rows: list[bytes] = []
    for y in range(size):
        row = bytearray([0])  # PNG filter type 0
        is_border_y = y == 0 or y == size - 1
        is_cross_y = abs(y - center) <= 4
        for x in range(size):
            if is_border_y or x == 0 or x == size - 1:
                row.extend(border)
            elif (y == center and abs(x - center) <= 8) or (x == center and is_cross_y):
                row.extend(mid)
            else:
                row.extend(bg)
        rows.append(bytes(row))

    raw = b"".join(rows)
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw, level=6)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


_CACHED_TILE_PNG = _render_grid_tile_png(256)


def _build_graticule_geojson(step_deg: int = 10) -> dict[str, Any]:
    """Generate global lat/lon vector graticule lines for crisp offline geographic framing."""
    features: list[dict[str, Any]] = []
    for lon in range(-180, 181, step_deg):
        features.append(
            {
                "type": "Feature",
                "properties": {"axis": "lon", "value": lon},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[lon, -80], [lon, 80]],
                },
            }
        )
    for lat in range(-80, 81, step_deg):
        features.append(
            {
                "type": "Feature",
                "properties": {"axis": "lat", "value": lat},
                "geometry": {
                    "type": "LineString",
                    "coordinates": [[-180, lat], [180, lat]],
                },
            }
        )
    return {"type": "FeatureCollection", "features": features}


_GRATICULE_GEOJSON = _build_graticule_geojson(5)


@lru_cache(maxsize=256)
def _render_terrarium_dem_png(z: int, x: int, y: int, size: int = 256) -> bytes:
    """Render a 256x256 MapLibre Terrarium elevation PNG tile for air-gapped 3D DEM terrain."""
    n = 2**max(0, min(z, 18))
    u = np.linspace(0.0, 1.0, size, dtype=np.float64)[None, :]
    v = np.linspace(0.0, 1.0, size, dtype=np.float64)[:, None]
    lon_rad = ((x + u) / n * 2.0 - 1.0) * math.pi
    lat_rad = np.arctan(np.sinh(math.pi * (1.0 - 2.0 * (y + v) / n)))

    # Multi-scale synthetic topographic valley + ridge relief (meters)
    elev_m = (
        420.0
        + 360.0 * np.sin(lon_rad * 140.0) * np.cos(lat_rad * 140.0)
        + 140.0 * np.sin(lon_rad * 380.0 + lat_rad * 310.0)
    )
    terrarium_val = np.clip(elev_m + 32768.0, 0.0, 65535.99)
    r = np.floor(terrarium_val / 256.0).astype(np.uint8)
    g = (np.floor(terrarium_val) % 256.0).astype(np.uint8)
    b = np.floor((terrarium_val - np.floor(terrarium_val)) * 256.0).astype(np.uint8)

    rgb = np.stack([r, g, b], axis=-1)
    pad = np.zeros((size, 1), dtype=np.uint8)
    raw_rows = np.concatenate([pad, rgb.reshape(size, size * 3)], axis=1).tobytes()
    ihdr = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    idat = zlib.compress(raw_rows, level=4)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", idat)
        + _png_chunk(b"IEND", b"")
    )


@router.get("/tiles/{z}/{x}/{y}.png")
def offline_basemap_tile(z: int, x: int, y: int) -> Response:
    """Serve deterministic offline gridded raster tile with immutable cache headers."""
    _ = (z, x, y, math.pi)
    return Response(
        content=_CACHED_TILE_PNG,
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/terrain/{z}/{x}/{y}.png")
def offline_terrain_tile(z: int, x: int, y: int) -> Response:
    """Serve 256x256 air-gapped Terrarium DEM elevation PNG tile for MapLibre 3D relief."""
    return Response(
        content=_render_terrarium_dem_png(z, x, y, 256),
        media_type="image/png",
        headers={"Cache-Control": "public, max-age=86400"},
    )


@router.get("/style.json")
def offline_basemap_style(request: Request) -> dict[str, Any]:
    """Serve a complete zero-external-network MapLibre GL style JSON."""
    base_prefix = f"{request.url.scheme}://{request.url.netloc}/api/v1/basemap"
    return {
        "version": 8,
        "name": "SAR-InSAR-Airgapped-Dark",
        "sources": {
            "offline-raster": {
                "type": "raster",
                "tiles": [f"{base_prefix}/tiles/{{z}}/{{x}}/{{y}}.png"],
                "tileSize": 256,
                "minzoom": 0,
                "maxzoom": 18,
            },
            "graticule": {
                "type": "geojson",
                "data": _GRATICULE_GEOJSON,
            },
            "terrain-dem": {
                "type": "raster-dem",
                "encoding": "terrarium",
                "tiles": [f"{base_prefix}/terrain/{{z}}/{{x}}/{{y}}.png"],
                "tileSize": 256,
                "minzoom": 0,
                "maxzoom": 14,
            },
            "hillshade-dem": {
                "type": "raster-dem",
                "encoding": "terrarium",
                "tiles": [f"{base_prefix}/terrain/{{z}}/{{x}}/{{y}}.png"],
                "tileSize": 256,
                "minzoom": 0,
                "maxzoom": 14,
            },
        },
        "layers": [
            {
                "id": "background",
                "type": "background",
                "paint": {"background-color": "#0b1120"},
            },
            {
                "id": "offline-tiles-layer",
                "type": "raster",
                "source": "offline-raster",
                "paint": {"raster-opacity": 0.9},
            },
            {
                "id": "terrain-hillshade",
                "type": "hillshade",
                "source": "hillshade-dem",
                "paint": {
                    "hillshade-shadow-color": "#020617",
                    "hillshade-highlight-color": "#38bdf8",
                    "hillshade-accent-color": "#1e3a5f",
                    "hillshade-exaggeration": 0.3,
                },
            },
            {
                "id": "graticule-lines",
                "type": "line",
                "source": "graticule",
                "paint": {
                    "line-color": "#1e3a5f",
                    "line-width": 0.8,
                    "line-opacity": 0.55,
                },
            },
        ],
    }
