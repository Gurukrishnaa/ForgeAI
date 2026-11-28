"""Current date and time tool."""

from datetime import datetime, timezone
from typing import Any


def run_current_date(args: dict[str, Any], **_: Any) -> dict[str, Any]:
    """Return the current UTC date and ISO timestamp."""
    _ = args
    now = datetime.now(timezone.utc)
    return {
        "utc_date": now.strftime("%Y-%m-%d"),
        "utc_iso": now.isoformat(),
    }
