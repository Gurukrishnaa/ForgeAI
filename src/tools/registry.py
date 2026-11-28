"""Registered tools available to ForgeAI-generated agents."""

from dataclasses import dataclass
from typing import Any, Callable

from src.tools.calculator import run_calculator
from src.tools.csv_lookup import run_csv_lookup
from src.tools.current_date import run_current_date
from src.tools.public_api import run_public_api

ToolHandler = Callable[..., dict[str, Any]]


@dataclass(frozen=True)
class ToolSpec:
    """Declarative specification and handler for a registered tool."""

    name: str
    description: str
    input_schema: dict[str, str]
    handler: ToolHandler


TOOL_REGISTRY: dict[str, ToolSpec] = {
    "csv_lookup": ToolSpec(
        name="csv_lookup",
        description="Search structured rows in uploaded CSV files by keyword or part/item identifier.",
        input_schema={"query": "string (required)", "filename": "string (optional)", "limit": "int (optional)"},
        handler=run_csv_lookup,
    ),
    "calculator": ToolSpec(
        name="calculator",
        description="Evaluate arithmetic expressions accurately (e.g. totals, percentages, lead-time sums).",
        input_schema={"expression": "string (required, e.g. '14 * 3 + 25.5')"},
        handler=run_calculator,
    ),
    "public_api": ToolSpec(
        name="public_api",
        description="Fetch data from a public HTTP/HTTPS GET endpoint when external live data is required.",
        input_schema={"url": "string (required, http or https URL)"},
        handler=run_public_api,
    ),
    "current_date": ToolSpec(
        name="current_date",
        description="Return the current UTC date and timestamp for time-sensitive policy interpretation.",
        input_schema={},
        handler=run_current_date,
    ),
}


def get_allowed_tools(tool_names: list[str]) -> dict[str, ToolSpec]:
    """Return only the registered ToolSpecs listed in tool_names; raise on unknown tools."""
    selected: dict[str, ToolSpec] = {}
    for name in tool_names:
        if name not in TOOL_REGISTRY:
            raise ValueError(f"Unregistered tool '{name}'. Allowed: {sorted(TOOL_REGISTRY.keys())}")
        selected[name] = TOOL_REGISTRY[name]
    return selected
