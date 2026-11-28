"""Public HTTP API GET tool for retrieving public JSON or text endpoints."""

import json
import urllib.request
from typing import Any
from urllib.parse import urlparse


def run_public_api(args: dict[str, Any], **_: Any) -> dict[str, Any]:
    """Fetch a public http/https URL using GET with a bounded timeout."""
    url = str(args.get("url", "")).strip()
    if not url:
        return {"error": "Missing 'url' argument."}

    parsed = urlparse(url)
    if parsed.scheme not in ("http", "https") or not parsed.netloc:
        return {"error": "Only valid http/https URLs are allowed."}

    req = urllib.request.Request(url, headers={"User-Agent": "ForgeAI/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=8) as resp:
            raw = resp.read(16_384).decode("utf-8", errors="replace")
            try:
                return {"url": url, "status": resp.status, "json": json.loads(raw)}
            except json.JSONDecodeError:
                return {"url": url, "status": resp.status, "text": raw[:2000]}
    except Exception as exc:
        return {"url": url, "error": f"HTTP request failed: {exc}"}
