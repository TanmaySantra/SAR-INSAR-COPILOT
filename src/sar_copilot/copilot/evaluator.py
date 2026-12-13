"""Offline agentic GIS benchmark evaluator (ThinkGeo / GeoAgentBench / PhiLiveBench metrics)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from sar_copilot.copilot.agent import CopilotOrchestrator
from sar_copilot.core.config import Settings


@dataclass(frozen=True)
class EvalCase:
    """Single spatial copilot evaluation task with expected tool and parameter assertions."""

    case_id: str
    prompt: str
    expected_tools: list[str]
    expected_args_subset: dict[str, Any]
    required_keywords: list[str]


DEFAULT_EVAL_CASES: list[EvalCase] = [
    EvalCase(
        case_id="dam_a_intersection",
        prompt="Show critical subsidence alerts intersecting Dam A",
        expected_tools=["intersect_alerts_with_assets"],
        expected_args_subset={"asset_name": "Dam A"},
        required_keywords=["EPSG:4326", "mm/yr"],
    ),
    EvalCase(
        case_id="regional_subsidence",
        prompt="Show all subsidence alerts below -10 mm/yr",
        expected_tools=["query_subsidence_alerts"],
        expected_args_subset={},
        required_keywords=["EPSG:4326", "mm/yr"],
    ),
    EvalCase(
        case_id="stac_sar_search",
        prompt="Search Sentinel-1 SAR scenes over AOI",
        expected_tools=["search_sar_scenes"],
        expected_args_subset={"collection": "sentinel-1-rtc"},
        required_keywords=["EPSG:4326"],
    ),
]


def evaluate_copilot_suite(
    orchestrator: CopilotOrchestrator | None = None,
    *,
    settings: Settings | None = None,
    cases: list[EvalCase] | None = None,
) -> dict[str, Any]:
    """Run offline agentic evaluation measuring ToolAcc, PEA (Parameter Accuracy), and AnsAcc."""
    agent = orchestrator or CopilotOrchestrator(settings=settings)
    eval_cases = cases or DEFAULT_EVAL_CASES

    tool_hits = 0
    param_hits = 0
    ans_hits = 0
    case_reports: list[dict[str, Any]] = []

    for case in eval_cases:
        res = agent.handle_prompt(case.prompt)
        trace = res.get("tool_trace", [])
        called_tools = [step.get("tool") for step in trace]

        tool_ok = all(exp in called_tools for exp in case.expected_tools)
        # Last-Attempt Alignment (PEA): validate final args of matching tool step.
        param_ok = True
        for exp_tool in case.expected_tools:
            matching_steps = [s for s in trace if s.get("tool") == exp_tool]
            if not matching_steps:
                param_ok = False
                break
            last_args = matching_steps[-1].get("args", {})
            for k, v in case.expected_args_subset.items():
                if last_args.get(k) != v:
                    param_ok = False
                    break

        reply_lower = str(res.get("reply", "")).lower()
        ans_ok = all(kw.lower() in reply_lower for kw in case.required_keywords)

        tool_hits += int(tool_ok)
        param_hits += int(param_ok)
        ans_hits += int(ans_ok)
        case_reports.append(
            {
                "case_id": case.case_id,
                "tool_acc": tool_ok,
                "pea": param_ok,
                "ans_acc": ans_ok,
                "called_tools": called_tools,
                "mode": res.get("mode"),
            }
        )

    total = max(1, len(eval_cases))
    return {
        "total_cases": len(eval_cases),
        "tool_acc": round(tool_hits / total, 4),
        "pea": round(param_hits / total, 4),
        "ans_acc": round(ans_hits / total, 4),
        "cases": case_reports,
    }
