"""
parser.py
=========
Log parsing engine for the AI SOC Analyst Assistant.

Supports auto-detection and structured extraction from:
    - Apache / Nginx access logs
    - SSH authentication logs (syslog-style)
    - Firewall logs (iptables-style)
    - Windows Event logs (text export)
    - Generic CSV log exports

Every parser normalizes its output into a common `pandas.DataFrame` schema:

    timestamp    : pd.Timestamp (or NaT if unparseable)
    ip_address   : str
    username     : str
    status       : str   ("Success" | "Failed" | "Unknown")
    protocol     : str   ("HTTP" | "SSH" | "TCP" | "UDP" | "Unknown")
    source       : str   (source IP/host)
    destination  : str   (destination IP/host/port)
    event_type   : str   (e.g. "Login Attempt", "HTTP Request", "Firewall Block")
    severity     : str   ("Low" | "Medium" | "High" | "Critical")
    raw_line     : str   (original untouched log line)
    log_format   : str   (detected format name)
"""

from __future__ import annotations

import io
import re
from datetime import datetime
from typing import Optional

import pandas as pd

from utils import get_logger

logger = get_logger(__name__)

COLUMNS = [
    "timestamp",
    "ip_address",
    "username",
    "status",
    "protocol",
    "source",
    "destination",
    "event_type",
    "severity",
    "raw_line",
    "log_format",
]

IP_REGEX = re.compile(r"(?:\d{1,3}\.){3}\d{1,3}")

# --------------------------------------------------------------------------- #
# Format-specific regex patterns
# --------------------------------------------------------------------------- #

# Apache/Nginx Combined Log Format:
# 127.0.0.1 - - [10/Oct/2023:13:55:36 -0700] "GET /index.html HTTP/1.1" 200 2326
APACHE_PATTERN = re.compile(
    r'(?P<ip>(?:\d{1,3}\.){3}\d{1,3})\s+\S+\s+(?P<user>\S+)\s+'
    r'\[(?P<time>[^\]]+)\]\s+"(?P<method>\S+)\s+(?P<path>\S+)\s+(?P<proto>[^"]+)"\s+'
    r'(?P<status>\d{3})\s+(?P<size>\S+)'
)

# SSH / syslog auth log:
# Oct 10 13:55:36 server sshd[1234]: Failed password for admin from 192.168.1.5 port 22 ssh2
SSH_PATTERN = re.compile(
    r'(?P<time>\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2})\s+\S+\s+sshd\[\d+\]:\s+'
    r'(?P<result>Failed|Accepted|Invalid user|Failed password for invalid user)\s+'
    r'(?:password for\s+)?(?:user\s+)?(?P<user>\S+)\s+from\s+(?P<ip>(?:\d{1,3}\.){3}\d{1,3})'
    r'(?:\s+port\s+(?P<port>\d+))?'
)

# Firewall (iptables-style):
# Oct 10 13:55:36 firewall kernel: IN=eth0 OUT= SRC=203.0.113.5 DST=10.0.0.1
# PROTO=TCP SPT=443 DPT=22 ACTION=BLOCK
FIREWALL_PATTERN = re.compile(
    r'(?P<time>\w{3}\s+\d{1,2}\s+\d{2}:\d{2}:\d{2}).*?'
    r'SRC=(?P<src>(?:\d{1,3}\.){3}\d{1,3})\s+DST=(?P<dst>(?:\d{1,3}\.){3}\d{1,3}).*?'
    r'PROTO=(?P<proto>\w+).*?(?:DPT=(?P<dport>\d+))?.*?(?:ACTION=(?P<action>\w+))?'
)

# Windows Event Log text export:
# 2023-10-10 13:55:36, Information, Microsoft-Windows-Security-Auditing,
# EventID 4625, An account failed to log on. Account Name: guest, Source: 10.0.0.7
WINDOWS_PATTERN = re.compile(
    r'(?P<time>\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}:\d{2}),\s*'
    r'(?P<level>\w+),\s*[^,]+,\s*EventID\s+(?P<event_id>\d+),\s*'
    r'(?P<message>.+)'
)

WIN_ACCOUNT_RE = re.compile(r"Account Name:\s*([\w\-\.\@]+)")
WIN_SOURCE_RE = re.compile(r"Source(?: Network Address)?:\s*((?:\d{1,3}\.){3}\d{1,3})")

# Windows Security Event IDs of interest, mapped to a human description & severity.
WINDOWS_EVENT_MAP = {
    "4624": ("Successful Logon", "Low"),
    "4625": ("Failed Logon", "Medium"),
    "4648": ("Explicit Credential Logon", "Medium"),
    "4672": ("Special Privileges Assigned", "High"),
    "4720": ("User Account Created", "Medium"),
    "4732": ("Member Added to Security Group", "High"),
    "1102": ("Audit Log Cleared", "Critical"),
}


# --------------------------------------------------------------------------- #
# Public API
# --------------------------------------------------------------------------- #

def parse_log_file(file_bytes: bytes, filename: str) -> pd.DataFrame:
    """
    Parse an uploaded log file (bytes) into a normalized DataFrame.

    Detects the file format based on extension and content heuristics,
    dispatches to the appropriate parser, and returns a DataFrame with
    the common schema defined in `COLUMNS`.

    Args:
        file_bytes: Raw bytes of the uploaded file.
        filename: Original filename, used to help detect CSV vs text logs.

    Returns:
        A `pandas.DataFrame` with columns matching `COLUMNS`. Returns an
        empty DataFrame (with correct columns) if nothing could be parsed.
    """
    try:
        text = file_bytes.decode("utf-8", errors="ignore")
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to decode uploaded file %s: %s", filename, exc)
        return _empty_df()

    if filename.lower().endswith(".csv"):
        return _parse_csv(text)

    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return _empty_df()

    records = []
    for line in lines:
        record = _parse_line(line)
        if record is not None:
            records.append(record)

    if not records:
        logger.warning("No lines matched any known log format in %s", filename)
        return _empty_df()

    df = pd.DataFrame(records, columns=COLUMNS)
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    return df


# --------------------------------------------------------------------------- #
# Internal helpers
# --------------------------------------------------------------------------- #

def _empty_df() -> pd.DataFrame:
    """Return an empty DataFrame with the correct schema."""
    return pd.DataFrame(columns=COLUMNS)


def _parse_line(line: str) -> Optional[dict]:
    """
    Try each known format's regex against a single log line, returning
    the first successful structured match.

    Args:
        line: A single raw log line.

    Returns:
        A dict matching (a subset of) `COLUMNS`, or None if no pattern matched.
    """
    if (rec := _try_apache(line)) is not None:
        return rec
    if (rec := _try_ssh(line)) is not None:
        return rec
    if (rec := _try_firewall(line)) is not None:
        return rec
    if (rec := _try_windows(line)) is not None:
        return rec
    return _fallback_generic(line)


def _try_apache(line: str) -> Optional[dict]:
    m = APACHE_PATTERN.search(line)
    if not m:
        return None
    status_code = m.group("status")
    severity = "Low"
    if status_code.startswith("4"):
        severity = "Medium"
    if status_code in {"401", "403"}:
        severity = "High"
    if status_code.startswith("5"):
        severity = "Medium"

    return {
        "timestamp": _parse_apache_time(m.group("time")),
        "ip_address": m.group("ip"),
        "username": m.group("user") if m.group("user") != "-" else "anonymous",
        "status": "Success" if status_code.startswith(("2", "3")) else "Failed",
        "protocol": "HTTP",
        "source": m.group("ip"),
        "destination": m.group("path"),
        "event_type": f"HTTP {m.group('method')} Request",
        "severity": severity,
        "raw_line": line,
        "log_format": "Apache",
    }


def _parse_apache_time(raw: str) -> Optional[datetime]:
    try:
        return datetime.strptime(raw.split()[0], "%d/%b/%Y:%H:%M:%S")
    except (ValueError, IndexError):
        return None


def _try_ssh(line: str) -> Optional[dict]:
    m = SSH_PATTERN.search(line)
    if not m:
        return None
    result = m.group("result")
    is_success = result.lower() == "accepted"
    severity = "Low" if is_success else "High"
    if "invalid user" in result.lower():
        severity = "Critical"

    return {
        "timestamp": _parse_syslog_time(m.group("time")),
        "ip_address": m.group("ip"),
        "username": m.group("user"),
        "status": "Success" if is_success else "Failed",
        "protocol": "SSH",
        "source": m.group("ip"),
        "destination": "localhost:22",
        "event_type": "SSH Login Attempt",
        "severity": severity,
        "raw_line": line,
        "log_format": "SSH",
    }


def _parse_syslog_time(raw: str) -> Optional[datetime]:
    try:
        current_year = datetime.now().year
        return datetime.strptime(f"{raw} {current_year}", "%b %d %H:%M:%S %Y")
    except ValueError:
        return None


def _try_firewall(line: str) -> Optional[dict]:
    m = FIREWALL_PATTERN.search(line)
    if not m:
        return None
    action = (m.group("action") or "LOG").upper()
    severity = "Medium" if action in {"BLOCK", "DROP", "DENY"} else "Low"

    return {
        "timestamp": _parse_syslog_time(m.group("time")),
        "ip_address": m.group("src"),
        "username": "N/A",
        "status": "Blocked" if action in {"BLOCK", "DROP", "DENY"} else "Allowed",
        "protocol": m.group("proto") or "Unknown",
        "source": m.group("src"),
        "destination": f"{m.group('dst')}:{m.group('dport') or ''}".rstrip(":"),
        "event_type": f"Firewall {action}",
        "severity": severity,
        "raw_line": line,
        "log_format": "Firewall",
    }


def _try_windows(line: str) -> Optional[dict]:
    m = WINDOWS_PATTERN.search(line)
    if not m:
        return None
    event_id = m.group("event_id")
    message = m.group("message")
    description, severity = WINDOWS_EVENT_MAP.get(event_id, ("Windows Event", "Low"))

    account_match = WIN_ACCOUNT_RE.search(message)
    source_match = WIN_SOURCE_RE.search(message)

    username = account_match.group(1) if account_match else "N/A"
    ip_address = source_match.group(1) if source_match else "N/A"

    status = "Failed" if "fail" in description.lower() else "Success"

    return {
        "timestamp": _parse_windows_time(m.group("time")),
        "ip_address": ip_address,
        "username": username,
        "status": status,
        "protocol": "Windows",
        "source": ip_address,
        "destination": "N/A",
        "event_type": f"{description} (EventID {event_id})",
        "severity": severity,
        "raw_line": line,
        "log_format": "Windows Event",
    }


def _parse_windows_time(raw: str) -> Optional[datetime]:
    try:
        return datetime.strptime(raw, "%Y-%m-%d %H:%M:%S")
    except ValueError:
        return None


def _fallback_generic(line: str) -> Optional[dict]:
    """
    Last-resort parser: extracts an IP address if present so the line is
    not silently dropped, tagging it as an "Unknown" format entry.
    """
    ip_match = IP_REGEX.search(line)
    if not ip_match:
        return None

    lower_line = line.lower()
    severity = "Low"
    if any(term in lower_line for term in ("fail", "denied", "block", "attack", "invalid")):
        severity = "Medium"
    if any(term in lower_line for term in ("critical", "breach", "compromise")):
        severity = "Critical"

    status = "Failed" if "fail" in lower_line or "denied" in lower_line else "Unknown"

    return {
        "timestamp": None,
        "ip_address": ip_match.group(0),
        "username": "N/A",
        "status": status,
        "protocol": "Unknown",
        "source": ip_match.group(0),
        "destination": "N/A",
        "event_type": "Generic Log Entry",
        "severity": severity,
        "raw_line": line,
        "log_format": "Generic",
    }


def _parse_csv(text: str) -> pd.DataFrame:
    """
    Parse a CSV-formatted log export. Attempts to map common column-name
    variants onto the canonical schema; falls back to leaving unmapped
    columns as-is.

    Args:
        text: Decoded CSV file content.

    Returns:
        A normalized DataFrame.
    """
    try:
        raw_df = pd.read_csv(io.StringIO(text))
    except Exception as exc:  # noqa: BLE001
        logger.error("Failed to parse CSV log: %s", exc)
        return _empty_df()

    raw_df.columns = [c.strip().lower().replace(" ", "_") for c in raw_df.columns]

    column_aliases = {
        "timestamp": ["timestamp", "time", "datetime", "date"],
        "ip_address": ["ip_address", "ip", "src_ip", "source_ip", "client_ip"],
        "username": ["username", "user", "account", "user_name"],
        "status": ["status", "result", "outcome"],
        "protocol": ["protocol", "proto"],
        "source": ["source", "src", "source_ip"],
        "destination": ["destination", "dst", "dest_ip", "destination_ip"],
        "event_type": ["event_type", "event", "action", "message"],
        "severity": ["severity", "level", "priority"],
    }

    normalized = pd.DataFrame(index=raw_df.index)
    for canonical, aliases in column_aliases.items():
        found_col = next((a for a in aliases if a in raw_df.columns), None)
        normalized[canonical] = raw_df[found_col] if found_col else "N/A"

    normalized["raw_line"] = raw_df.astype(str).agg(",".join, axis=1)
    normalized["log_format"] = "CSV"

    normalized["timestamp"] = pd.to_datetime(normalized["timestamp"], errors="coerce")
    normalized["severity"] = normalized["severity"].apply(_normalize_severity)
    normalized["status"] = normalized["status"].fillna("Unknown").astype(str)

    return normalized[COLUMNS]


def _normalize_severity(value) -> str:  # type: ignore[no-untyped-def]
    """Map arbitrary severity strings/numbers onto the 4-level scale."""
    if value is None or (isinstance(value, float) and pd.isna(value)):
        return "Low"
    val = str(value).strip().lower()
    if val in {"critical", "crit", "5", "emergency"}:
        return "Critical"
    if val in {"high", "4", "error"}:
        return "High"
    if val in {"medium", "med", "3", "warning", "warn"}:
        return "Medium"
    return "Low"
