"""Multi-channel early-warning notification dispatcher (Webhook, Slack, Teams, SMTP)."""

from __future__ import annotations

import json
import logging
import smtplib
from email.message import EmailMessage
from typing import Any, Literal
from urllib.request import Request, urlopen

logger = logging.getLogger(__name__)

NotificationChannel = Literal["webhook", "slack", "teams", "email"]


def build_alert_payload(
    *,
    channel: NotificationChannel,
    aoi_name: str,
    critical_count: int,
    max_velocity_mm_yr: float,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Format channel-specific alert notification payloads."""
    summary_text = (
        f"[SAR+InSAR Alert] AOI '{aoi_name}': {critical_count} critical points "
        f"(peak velocity {max_velocity_mm_yr:.2f} mm/yr)."
    )
    if channel == "slack":
        return {
            "text": summary_text,
            "blocks": [
                {
                    "type": "header",
                    "text": {"type": "plain_text", "text": f"InSAR Alert: {aoi_name}"},
                },
                {"type": "section", "text": {"type": "mrkdwn", "text": summary_text}},
            ],
        }
    if channel == "teams":
        return {
            "@type": "MessageCard",
            "@context": "https://schema.org/extensions",
            "summary": summary_text,
            "themeColor": "EF4444",
            "title": f"All-Weather SAR + InSAR Alert ({aoi_name})",
            "text": summary_text,
        }
    return {
        "event": "insar.critical_alert",
        "aoi_name": aoi_name,
        "critical_count": critical_count,
        "peak_velocity_mm_yr": max_velocity_mm_yr,
        "message": summary_text,
        "details": details or {},
    }


def dispatch_notification(
    *,
    channel: NotificationChannel,
    aoi_name: str,
    critical_count: int,
    max_velocity_mm_yr: float,
    target_url: str = "",
    email_to: str = "",
    smtp_host: str = "",
    smtp_port: int = 587,
    dry_run: bool = False,
    details: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Send an early-warning alert or emit an audited dry-run dispatch record."""
    payload = build_alert_payload(
        channel=channel,
        aoi_name=aoi_name,
        critical_count=critical_count,
        max_velocity_mm_yr=max_velocity_mm_yr,
        details=details,
    )

    if dry_run:
        return {
            "channel": channel,
            "status": "dry_run",
            "target": email_to if channel == "email" else target_url,
            "payload": payload,
        }

    if channel in {"webhook", "slack", "teams"}:
        if not target_url.startswith(("http://", "https://")):
            return {
                "channel": channel,
                "status": "skipped_invalid_url",
                "target": target_url,
                "payload": payload,
            }
        req = Request(
            target_url,
            data=json.dumps(payload).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urlopen(req, timeout=8) as resp:  # noqa: S310
            return {
                "channel": channel,
                "status": "sent",
                "http_status": int(resp.status),
                "target": target_url,
            }

    if channel == "email":
        if not smtp_host or not email_to:
            return {
                "channel": "email",
                "status": "skipped_unconfigured_smtp",
                "target": email_to,
                "payload": payload,
            }
        msg = EmailMessage()
        msg["Subject"] = f"SAR + InSAR Critical Alert: {aoi_name}"
        msg["From"] = "alerts@sar-copilot.local"
        msg["To"] = email_to
        msg.set_content(payload["message"])
        with smtplib.SMTP(smtp_host, smtp_port, timeout=8) as server:
            server.send_message(msg)
        return {"channel": "email", "status": "sent", "target": email_to}

    return {"channel": channel, "status": "unsupported"}
