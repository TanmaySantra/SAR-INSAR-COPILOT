"""Unit & API tests for Phase C: Asset upload, Plan-and-React memory/SSE, Eval suite, PDF."""

from __future__ import annotations

import json
from pathlib import Path

from fastapi.testclient import TestClient

from sar_copilot.copilot.evaluator import evaluate_copilot_suite
from scripts.seed_demo_lake import seed_demo_lake


def test_asset_upload_geojson_and_multipart(api_client: TestClient) -> None:
    geojson_fc = {
        "type": "FeatureCollection",
        "features": [
            {
                "type": "Feature",
                "properties": {"asset_name": "Bridge Alpha", "asset_type": "bridge"},
                "geometry": {
                    "type": "Polygon",
                    "coordinates": [
                        [
                            [78.475, 30.375],
                            [78.485, 30.375],
                            [78.485, 30.385],
                            [78.475, 30.385],
                            [78.475, 30.375],
                        ]
                    ],
                },
            }
        ],
    }

    resp = api_client.post(
        "/api/v1/lake/upload-assets-geojson",
        json={
            "dataset_name": "custom_assets.parquet",
            "default_asset_type": "bridge",
            "geojson": geojson_fc,
            "append": False,
        },
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["asset_count"] == 1
    assert "bridge" in body["asset_types"]

    # Multipart upload
    mp_resp = api_client.post(
        "/api/v1/lake/upload-assets",
        data={
            "dataset_name": "custom_assets.parquet",
            "default_asset_type": "bridge",
            "append": "true",
        },
        files={
            "file": (
                "extra.geojson",
                json.dumps(
                    {
                        "type": "FeatureCollection",
                        "features": [
                            {
                                "type": "Feature",
                                "properties": {"asset_name": "Dam Beta", "asset_type": "dam"},
                                "geometry": geojson_fc["features"][0]["geometry"],
                            }
                        ],
                    }
                ).encode("utf-8"),
                "application/geo+json",
            )
        },
    )
    assert mp_resp.status_code == 200
    assert mp_resp.json()["asset_count"] == 2


def test_copilot_session_memory_plan_sse_and_eval(api_client: TestClient) -> None:
    settings = api_client.app.state.settings
    seed_demo_lake(Path(settings.geoparquet_dir))

    # Turn 1 establishes session context around Dam A
    r1 = api_client.post(
        "/api/v1/copilot/chat",
        json={"prompt": "Show critical subsidence alerts intersecting Dam A", "session_id": "s1"},
    )
    assert r1.status_code == 200
    b1 = r1.json()
    assert b1["session_id"] == "s1"
    assert len(b1["plan"]) >= 2

    # Turn 2 uses follow-up pronoun referencing prior session context
    r2 = api_client.post(
        "/api/v1/copilot/chat",
        json={"prompt": "Filter those below -10 mm/yr", "session_id": "s1"},
    )
    assert r2.status_code == 200
    assert len(r2.json()["alerts"]) >= len(b1["alerts"])

    # SSE stream returns plan, tool, final events
    stream_resp = api_client.post(
        "/api/v1/copilot/chat/stream",
        json={"prompt": "Show critical subsidence alerts intersecting Dam A", "session_id": "s2"},
    )
    assert stream_resp.status_code == 200
    assert "event: plan" in stream_resp.text
    assert "event: final" in stream_resp.text

    # Offline evaluation suite scores ToolAcc / PEA / AnsAcc
    eval_report = evaluate_copilot_suite(settings=settings)
    assert eval_report["tool_acc"] == 1.0
    assert eval_report["pea"] == 1.0
    assert eval_report["ans_acc"] == 1.0


def test_executive_risk_briefing_pdf_and_markdown(api_client: TestClient) -> None:
    settings = api_client.app.state.settings
    seed_demo_lake(Path(settings.geoparquet_dir))

    pdf_resp = api_client.post(
        "/api/v1/reports/briefing",
        json={"dataset": "demo_insar.parquet", "asset_name": "Dam A", "format": "pdf"},
    )
    assert pdf_resp.status_code == 200
    assert pdf_resp.headers["content-type"].startswith("application/pdf")
    assert pdf_resp.content.startswith(b"%PDF-1.4")
    assert b"%%EOF" in pdf_resp.content

    md_resp = api_client.post(
        "/api/v1/reports/briefing",
        json={"dataset": "demo_insar.parquet", "format": "markdown"},
    )
    assert md_resp.status_code == 200
    assert "Executive Risk Briefing" in md_resp.json()["content"]

    escape_resp = api_client.post(
        "/api/v1/reports/briefing",
        json={"dataset": "../../secret.parquet", "format": "json"},
    )
    assert escape_resp.status_code == 404

    demo_fc = api_client.post(
        "/api/v1/insar/forecast",
        json={"aoi_name": "demo", "horizon_days": 60},
    )
    assert demo_fc.status_code == 200
    assert len(demo_fc.json()["point_forecasts"]) >= 1

    import pandas as pd

    from sar_copilot.pipelines.insar.anomaly import score_insar_dataframe

    nan_df = pd.DataFrame(
        [
            {
                "point_id": "nan_row",
                "lat": 30.38,
                "lon": 78.48,
                "coherence": 0.9,
                "dates": float("nan"),
                "displacement_series_mm": float("nan"),
            }
        ]
    )
    scored = score_insar_dataframe(nan_df)
    assert scored.loc[0, "severity"] == "low"
