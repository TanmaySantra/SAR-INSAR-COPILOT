"""Executive GeoAI + InSAR Risk Briefing generator (PDF 1.4 & Markdown)."""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import geopandas as gpd

from sar_copilot.core.config import Settings
from sar_copilot.core.exceptions import ResourceNotFoundError
from sar_copilot.pipelines.insar.forecasting import evaluate_hybrid_pew_aew
from sar_copilot.pipelines.lake.duckdb_store import SpatialLake


def _escape_pdf_text(line: str) -> str:
    """Escape PDF literal string parentheses/backslashes and force clean ASCII."""
    safe = line.encode("ascii", errors="replace").decode("ascii")
    return safe.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def build_minimal_pdf(lines: list[str], *, title: str = "SAR + InSAR Risk Briefing") -> bytes:
    """Build a valid multi-line single/multi-page PDF 1.4 document using only Python stdlib."""
    lines_per_page = 48
    pages_lines = [
        lines[i : i + lines_per_page] for i in range(0, max(1, len(lines)), lines_per_page)
    ]

    # Object layout: 1=Catalog, 2=Pages, 3=Font, then pairs (PageObj, ContentObj)
    objects: list[bytes] = []
    num_pages = len(pages_lines)
    page_obj_ids = [4 + 2 * i for i in range(num_pages)]

    kids_str = " ".join(f"{pid} 0 R" for pid in page_obj_ids)
    objects.append(b"1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n")
    pages_obj = (
        f"2 0 obj\n<< /Type /Pages /Kids [{kids_str}] /Count {num_pages} >>\nendobj\n"
    ).encode("ascii")
    objects.append(pages_obj)
    objects.append(
        b"3 0 obj\n<< /Type /Font /Subtype /Type1 /BaseFont /Courier >>\nendobj\n"
    )

    for idx, page_lines in enumerate(pages_lines):
        page_id = 4 + 2 * idx
        content_id = page_id + 1
        stream_cmds = ["BT", "/F1 11 Tf", "45 755 Td", f"({ _escape_pdf_text(title) }) Tj"]
        stream_cmds.append("/F1 9 Tf")
        stream_cmds.append("0 -18 Td")
        for ln in page_lines:
            stream_cmds.append(f"0 -14 Td ({ _escape_pdf_text(ln[:95]) }) Tj")
        stream_cmds.append("ET")
        stream_bytes = "\n".join(stream_cmds).encode("ascii")

        page_obj = (
            f"{page_id} 0 obj\n"
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {content_id} 0 R >>\n"
            f"endobj\n"
        ).encode("ascii")
        content_obj = (
            f"{content_id} 0 obj\n<< /Length {len(stream_bytes)} >>\n"
            f"stream\n"
        ).encode("ascii") + stream_bytes + b"\nendstream\nendobj\n"
        objects.append(page_obj)
        objects.append(content_obj)

    chunks = [b"%PDF-1.4\n"]
    offsets: list[int] = [0]
    for obj in objects:
        offsets.append(sum(len(c) for c in chunks))
        chunks.append(obj)

    xref_pos = sum(len(c) for c in chunks)
    xref_lines = [f"xref\n0 {len(objects) + 1}\n0000000000 65535 f \n".encode("ascii")]
    for off in offsets[1:]:
        xref_lines.append(f"{off:010d} 00000 n \n".encode("ascii"))
    trailer = (
        f"trailer\n<< /Size {len(objects) + 1} /Root 1 0 R >>\n"
        f"startxref\n{xref_pos}\n%%EOF\n"
    ).encode("ascii")
    chunks.extend(xref_lines)
    chunks.append(trailer)
    return b"".join(chunks)


class ReportService:
    """Generates executive InSAR + GeoAI early-warning risk briefings."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.lake = SpatialLake(settings.geoparquet_dir)

    def _resolve_points_path(self, dataset: str) -> Path:
        base = self.settings.geoparquet_dir.resolve()
        path = (base / dataset).resolve()
        if base not in path.parents and path != base:
            raise ResourceNotFoundError(
                f"Dataset path escapes geoparquet_dir: {dataset}",
                details={"dataset": dataset},
            )
        if not path.exists():
            alt = (base / f"{dataset}_insar.parquet").resolve()
            if (base in alt.parents or alt == base) and alt.exists():
                return alt
            raise ResourceNotFoundError(
                f"Dataset not found for briefing: {dataset}",
                details={"path": str(path)},
            )
        return path

    def generate_briefing_data(
        self,
        *,
        dataset: str = "demo_insar.parquet",
        assets_dataset: str = "demo_assets.parquet",
        asset_name: str | None = None,
        max_velocity_mm_yr: float = -10.0,
        min_coherence: float = 0.45,
        copilot_notes: str | None = None,
    ) -> dict[str, Any]:
        """Compile statistics, top critical scatterers, and PEW+AEW forecast for reporting."""
        points_path = self._resolve_points_path(dataset)
        gdf = gpd.read_parquet(points_path)
        coherent = gdf[gdf["coherence"] >= min_coherence]

        assets_path = (self.settings.geoparquet_dir / assets_dataset).resolve()
        asset_hits: list[dict[str, Any]] = []
        if assets_path.exists():
            asset_hits = self.lake.query_points_intersecting_assets(
                points_parquet=points_path,
                assets_parquet=assets_path,
                asset_name=asset_name,
                max_velocity_mm_yr=max_velocity_mm_yr,
                min_coherence=min_coherence,
                limit=15,
            )

        top_points = self.lake.query_high_risk_points(
            parquet_file=points_path,
            max_velocity_mm_yr=max_velocity_mm_yr,
            min_coherence=min_coherence,
            limit=10,
        )

        forecast_summary = evaluate_hybrid_pew_aew(coherent, horizon_days=60)
        return {
            "generated_at": datetime.now(UTC).isoformat(),
            "dataset": points_path.name,
            "total_points": int(len(gdf)),
            "coherent_points": int(len(coherent)),
            "high_risk_count": len(top_points),
            "asset_intersection_count": len(asset_hits),
            "pew_triggered_points": forecast_summary.pew_triggered_points,
            "aew_cluster_count": forecast_summary.aew_cluster_count,
            "aew_affected_area_m2": forecast_summary.aew_affected_area_m2,
            "combined_alert_level": forecast_summary.combined_alert_level,
            "top_points": top_points,
            "asset_hits": asset_hits,
            "copilot_notes": (
                copilot_notes or "Automated All-Weather SAR + InSAR telemetry summary."
            ),
        }

    def render_markdown(self, summary: dict[str, Any]) -> str:
        """Render briefing dictionary into structured Markdown."""
        lines = [
            "# All-Weather SAR + InSAR Executive Risk Briefing",
            f"- **Generated:** {summary['generated_at']}",
            f"- **Dataset:** `{summary['dataset']}` (CRS: EPSG:4326)",
            f"- **Coherent Scatterers:** {summary['coherent_points']} / {summary['total_points']}",
            f"- **Hybrid Early Warning Level:** `{summary['combined_alert_level'].upper()}` "
            f"(PEW Points: {summary['pew_triggered_points']}, "
            f"AEW Clusters: {summary['aew_cluster_count']}, "
            f"Affected Area: {summary['aew_affected_area_m2']:.1f} m2)",
            "",
            "## Summary Notes",
            summary["copilot_notes"],
            "",
            "## Top Critical Scatterers",
            "| Point ID | Lat | Lon | Velocity (mm/yr) | Coherence |",
            "|---|---:|---:|---:|---:|",
        ]
        for pt in summary["top_points"][:10]:
            lines.append(
                f"| {pt['point_id']} | {pt['lat']:.5f} | {pt['lon']:.5f} | "
                f"{pt['velocity_mm_yr']:.2f} | {pt['coherence']:.2f} |"
            )
        if summary["asset_hits"]:
            lines.extend(
                [
                    "",
                    "## Asset Intersections",
                    "| Point ID | Asset | Velocity (mm/yr) |",
                    "|---|---|---:|",
                ]
            )
            for hit in summary["asset_hits"][:10]:
                lines.append(
                    f"| {hit['point_id']} | {hit.get('asset_name', 'N/A')} | "
                    f"{hit['velocity_mm_yr']:.2f} |"
                )
        return "\n".join(lines)

    def render_pdf(self, summary: dict[str, Any]) -> bytes:
        """Render briefing dictionary into a valid binary PDF document."""
        lines = [
            f"Generated (UTC): {summary['generated_at']}",
            f"Dataset: {summary['dataset']} | CRS: EPSG:4326",
            f"Coherent Scatterers: {summary['coherent_points']} / {summary['total_points']}",
            (
                f"Early Warning: {summary['combined_alert_level'].upper()} | "
                f"PEW: {summary['pew_triggered_points']} | "
                f"AEW Area: {summary['aew_affected_area_m2']:.1f} m2"
            ),
            "-" * 78,
            f"Notes: {summary['copilot_notes']}",
            "-" * 78,
            "TOP CRITICAL SCATTERERS (PointID | Lat, Lon | Vel mm/yr | Coh):",
        ]
        for pt in summary["top_points"][:15]:
            lines.append(
                f"  {pt['point_id']:<18} {pt['lat']:8.5f},{pt['lon']:9.5f}  "
                f"{pt['velocity_mm_yr']:7.2f} mm/yr  coh={pt['coherence']:.2f}"
            )
        if summary["asset_hits"]:
            lines.append("-" * 78)
            lines.append("INFRASTRUCTURE ASSET INTERSECTIONS:")
            for hit in summary["asset_hits"][:15]:
                lines.append(
                    f"  {hit['point_id']:<18} -> {str(hit.get('asset_name', 'N/A')):<18} "
                    f"{hit['velocity_mm_yr']:7.2f} mm/yr"
                )
        return build_minimal_pdf(lines, title="HELIWARE ALL-WEATHER SAR + INSAR BRIEFING")
