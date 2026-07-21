"""
utils.py
========
Shared utility functions used across the AI SOC Analyst Assistant:
logging setup, directory management, file validation, and small
data-conversion helpers.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Iterable, Union

import pandas as pd

from config import get_settings

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_configured = False


def get_logger(name: str) -> logging.Logger:
    """
    Return a configured module-level logger.

    Ensures the root logging configuration is only applied once per
    process, then returns a named logger (typically `__name__`).

    Args:
        name: Logger name, conventionally the calling module's `__name__`.

    Returns:
        A configured `logging.Logger` instance.
    """
    global _configured
    if not _configured:
        logging.basicConfig(
            level=logging.INFO,
            format=_LOG_FORMAT,
            stream=sys.stdout,
        )
        _configured = True
    return logging.getLogger(name)


logger = get_logger(__name__)


def ensure_directories(paths: Iterable[Union[str, Path]]) -> None:
    """
    Create every directory in `paths` if it does not already exist.

    Args:
        paths: An iterable of directory paths (str or Path).
    """
    for p in paths:
        path_obj = Path(p)
        try:
            path_obj.mkdir(parents=True, exist_ok=True)
        except OSError as exc:
            logger.warning("Could not create directory %s: %s", path_obj, exc)


def human_readable_size(num_bytes: int) -> str:
    """
    Convert a byte count into a human-readable string (e.g. "1.4 MB").

    Args:
        num_bytes: File size in bytes.

    Returns:
        A human-friendly size string.
    """
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024.0:
            return f"{size:.1f} {unit}"
        size /= 1024.0
    return f"{size:.1f} TB"


class FileValidationError(Exception):
    """Raised when an uploaded file fails validation checks."""


def validate_uploaded_file(uploaded_file) -> None:  # type: ignore[no-untyped-def]
    """
    Validate a Streamlit `UploadedFile` object before processing.

    Checks:
        - File is not empty.
        - File size does not exceed the configured maximum.
        - File extension is one of the supported types.

    Args:
        uploaded_file: The Streamlit `UploadedFile` instance.

    Raises:
        FileValidationError: If any validation check fails.
    """
    settings = get_settings()

    if uploaded_file is None:
        raise FileValidationError("No file was uploaded.")

    if uploaded_file.size == 0:
        raise FileValidationError("The uploaded file is empty.")

    max_bytes = settings.max_upload_size_mb * 1024 * 1024
    if uploaded_file.size > max_bytes:
        raise FileValidationError(
            f"File exceeds the maximum allowed size of {settings.max_upload_size_mb} MB."
        )

    suffix = Path(uploaded_file.name).suffix.lower().lstrip(".")
    if suffix not in {"txt", "csv", "log"}:
        raise FileValidationError(
            f"Unsupported file type '.{suffix}'. Please upload a .txt, .csv, or .log file."
        )


def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """
    Serialize a DataFrame to CSV-encoded bytes for Streamlit download buttons.

    Args:
        df: The DataFrame to serialize.

    Returns:
        UTF-8 encoded CSV bytes.
    """
    return df.to_csv(index=False).encode("utf-8")


def safe_get(dictionary: dict, key: str, default=None):  # type: ignore[no-untyped-def]
    """
    Safely fetch a key from a dictionary, returning `default` if missing
    or if the dictionary itself is falsy/None.

    Args:
        dictionary: The dictionary to read from.
        key: The key to look up.
        default: Value returned if `key` is not present.

    Returns:
        The value at `key`, or `default`.
    """
    if not dictionary:
        return default
    return dictionary.get(key, default)
