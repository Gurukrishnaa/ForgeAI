"""Application configuration and secret loading for ForgeAI."""

import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()


@dataclass(frozen=True)
class AppConfig:
    """Runtime configuration loaded from environment variables or Streamlit secrets."""

    gemini_api_key: str | None
    gemini_model: str


def _get_secret(key: str, default: str | None = None) -> str | None:
    """Read a setting from environment variables first, then Streamlit secrets."""
    value = os.getenv(key)
    if value:
        return value.strip()

    try:
        import streamlit as st

        if key in st.secrets:
            secret_val = str(st.secrets[key]).strip()
            if secret_val:
                return secret_val
    except Exception:
        pass

    return default


def load_config() -> AppConfig:
    """Load application configuration without exposing secret values."""
    return AppConfig(
        gemini_api_key=_get_secret("GEMINI_API_KEY"),
        gemini_model=_get_secret("GEMINI_MODEL", "gemini-3.8-flash") or "gemini-3.8-flash",
    )
