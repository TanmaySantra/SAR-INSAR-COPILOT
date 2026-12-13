"""CLI script running offline ThinkGeo/GeoAgentBench-style Copilot evaluation."""

from __future__ import annotations

import json

from sar_copilot.copilot.evaluator import evaluate_copilot_suite
from sar_copilot.core.config import get_settings


def main() -> None:
    """Execute the Copilot evaluation suite against seeded lake datasets."""
    settings = get_settings()
    report = evaluate_copilot_suite(settings=settings)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
