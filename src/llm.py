"""Shared Gemini LLM client with JSON parsing and bounded repair retries."""

import json
import re
import time
from typing import Any, Callable

from google import genai
from google.genai import types

from src.config import load_config

_CODE_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)

TextGenerator = Callable[[str, str | None], str]


def _strip_json_fences(raw: str) -> str:
    cleaned = raw.strip()
    if cleaned.startswith("```"):
        cleaned = _CODE_FENCE_RE.sub("", cleaned).strip()
    return cleaned


def extract_json_object(raw: str) -> dict[str, Any]:
    """Parse a JSON object from raw model output, stripping markdown fences if present."""
    cleaned = _strip_json_fences(raw)
    try:
        parsed = json.loads(cleaned)
    except json.JSONDecodeError:
        start = cleaned.find("{")
        end = cleaned.rfind("}")
        if start == -1 or end <= start:
            raise ValueError("Model output did not contain a valid JSON object.")
        parsed = json.loads(cleaned[start : end + 1])

    if not isinstance(parsed, dict):
        raise ValueError("Expected top-level JSON object (dict).")
    return parsed


def make_gemini_generator(api_key: str | None = None, model: str | None = None) -> TextGenerator:
    """Create a TextGenerator backed by the Gemini API."""
    cfg = load_config()
    resolved_key = api_key or cfg.gemini_api_key
    resolved_model = model or cfg.gemini_model
    if not resolved_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add it to .env locally or Streamlit Secrets."
        )

    client = genai.Client(api_key=resolved_key)

    def _generate(prompt: str, system_instruction: str | None = None) -> str:
        config = types.GenerateContentConfig(
            system_instruction=system_instruction,
            response_mime_type="application/json",
            temperature=0.2,
        )
        for attempt in range(4):
            try:
                response = client.models.generate_content(
                    model=resolved_model,
                    contents=prompt,
                    config=config,
                )
                text = getattr(response, "text", None)
                if not text:
                    raise RuntimeError("Gemini returned an empty response.")
                return text
            except Exception as exc:
                msg = str(exc)
                if ("429" in msg or "RESOURCE_EXHAUSTED" in msg) and attempt < 3:
                    time.sleep(15 * (attempt + 1))
                    continue
                raise
        raise RuntimeError("Gemini generation failed after retries.")

    return _generate


def generate_validated_json(
    prompt: str,
    validator: Callable[[dict[str, Any]], Any],
    generator: TextGenerator,
    system_instruction: str | None = None,
    max_repairs: int = 2,
) -> Any:
    """Call the model, parse JSON, and run validator with bounded repair retries."""
    last_error = ""
    last_raw = ""

    for attempt in range(max_repairs + 1):
        if attempt == 0:
            current_prompt = prompt
        else:
            current_prompt = (
                "Your previous output failed JSON/schema validation.\n"
                f"Validation error: {last_error}\n"
                f"Previous output:\n{last_raw}\n\n"
                "Return ONLY a valid JSON object that fixes this error and matches the required schema."
            )

        last_raw = generator(current_prompt, system_instruction)
        try:
            payload = extract_json_object(last_raw)
            return validator(payload)
        except Exception as exc:
            last_error = str(exc)

    raise ValueError(f"Failed to produce valid structured output after {max_repairs + 1} attempts: {last_error}")
