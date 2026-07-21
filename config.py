"""
config.py
=========
Centralized application configuration for the AI SOC Analyst Assistant.

Loads environment variables (via python-dotenv) and exposes a cached
`Settings` object used across the whole application. No API keys are ever
hardcoded — everything comes from `.env` (see `.env.example`).
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path

from dotenv import load_dotenv

# Load .env file (if present) as early as possible.
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class Settings:
    """
    Immutable application settings.

    Attributes:
        google_api_key: API key for Google Gemini, read from the
            GOOGLE_API_KEY environment variable.
        model_name: The Gemini model identifier to use for all LLM calls.
        temperature: Sampling temperature for the LLM (lower = more
            deterministic, preferred for SOC analysis consistency).
        max_output_tokens: Maximum tokens the LLM may generate per call.
        base_dir: Root directory of the project.
        logs_dir: Directory containing sample/uploaded log files.
        reports_dir: Directory where generated PDF reports are written.
        screenshots_dir: Directory containing UI screenshots for the README.
        assets_dir: Directory containing static assets (e.g. logos).
        brute_force_threshold: Number of failed logins from a single IP
            within the dataset before it is flagged as a brute-force source.
        critical_score_threshold: Minimum overall threat score (0-100)
            classified as "Critical".
        high_score_threshold: Minimum overall threat score classified as
            "High".
        medium_score_threshold: Minimum overall threat score classified as
            "Medium".
        app_env: Deployment environment name (development/production).
    """

    google_api_key: str = field(default_factory=lambda: os.getenv("GOOGLE_API_KEY", ""))
    model_name: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    temperature: float = field(default_factory=lambda: float(os.getenv("GEMINI_TEMPERATURE", "0.2")))
    max_output_tokens: int = field(default_factory=lambda: int(os.getenv("GEMINI_MAX_TOKENS", "2048")))

    base_dir: Path = field(default_factory=lambda: BASE_DIR)
    logs_dir: Path = field(default_factory=lambda: BASE_DIR / "logs")
    reports_dir: Path = field(default_factory=lambda: BASE_DIR / "reports")
    screenshots_dir: Path = field(default_factory=lambda: BASE_DIR / "screenshots")
    assets_dir: Path = field(default_factory=lambda: BASE_DIR / "assets")

    brute_force_threshold: int = field(default_factory=lambda: int(os.getenv("BRUTE_FORCE_THRESHOLD", "5")))
    critical_score_threshold: int = 80
    high_score_threshold: int = 60
    medium_score_threshold: int = 30

    app_env: str = field(default_factory=lambda: os.getenv("APP_ENV", "development"))

    max_upload_size_mb: int = field(default_factory=lambda: int(os.getenv("MAX_UPLOAD_SIZE_MB", "20")))


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """
    Return a cached, process-wide `Settings` instance.

    Using `lru_cache` ensures `.env` is parsed only once and every module
    that calls `get_settings()` receives the exact same configuration
    object, avoiding redundant environment lookups.
    """
    return Settings()
