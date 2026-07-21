"""
tools.py
========
The five core "tools" used by the LangGraph SOC agent:

    1. Log Summary Tool             -> summarize_logs()
    2. Threat Classification Tool   -> classify_threats()
    3. MITRE ATT&CK Mapping Tool     -> map_mitre_techniques()
    4. Incident Recommendation Tool -> generate_recommendations()
    5. PDF Generator Tool           -> trigger_pdf_generation() (delegates to report.py)

Each tool is a plain, well-typed Python function so it can be called
directly from LangGraph nodes (agent.py) as well as unit-tested in
isolation. Tools that require reasoning (recommendations) call Gemini
through `langchain_google_genai.ChatGoogleGenerativeAI`.
"""

from __future__ import annotations

import json
import re
from typing import Callable, Optional

import pandas as pd
from langchain_google_genai import ChatGoogleGenerativeAI

from config import get_settings
from mitre import map_event_to_technique
from prompts import (
    format_incident_response_prompt,
)
from utils import get_logger

logger = get_logger(__name__)

_llm_instance: Optional[ChatGoogleGenerativeAI] = None


def get_llm() -> ChatGoogleGenerativeAI:
    """
    Return a singleton `ChatGoogleGenerativeAI` client configured from
    application settings. Reused across tool calls to avoid re-creating
    the client on every invocation.

    Returns:
        A configured Gemini chat model client.

    Raises:
        RuntimeError: If no Google API key is configured.
    """
    global _llm_instance
    settings = get_settings()

    if not settings.google_api_key:
        raise RuntimeError(
            "GOOGLE_API_KEY is not set. Please add it to your .env file "
            "(see .env.example)."
        )

    if _llm_instance is None:
        _llm_instance = ChatGoogleGenerativeAI(
            model=settings.model_name,
            google_api_key=settings.google_api_key,
            temperature=settings.temperature,
            max_output_tokens=settings.max_output_tokens,
        )
    return _llm_instance


# --------------------------------------------------------------------------- #
# Tool 1: Log Summary Tool
# --------------------------------------------------------------------------- #

def summarize_logs(df: pd.DataFrame) -> dict:
    """
    Produce a statistical summary of a parsed log DataFrame.

    Args:
        df: The normalized log DataFrame (see `parser.py` schema).

    Returns:
        A dict with keys: total_entries, severity_counts, event_type_counts,
        status_counts, unique_ip_count, top_ips, log_formats.
    """
    if df is None or df.empty:
        return {
            "total_entries": 0,
            "severity_counts": {},
            "event_type_counts": {},
            "status_counts": {},
            "unique_ip_count": 0,
            "top_ips": {},
            "log_formats": [],
        }

    severity_counts = df["severity"].value_counts().to_dict()
    event_type_counts = df["event_type"].value_counts().head(10).to_dict()
    status_counts = df["status"].value_counts().to_dict()
    unique_ip_count = df.loc[df["ip_address"] != "N/A", "ip_address"].nunique()

    failed_df = df[df["status"] == "Failed"]
    top_ips = (
        failed_df["ip_address"]
        .value_counts()
        .head(10)
        .to_dict()
    )
    log_formats = df["log_format"].unique().tolist()

    return {
        "total_entries": int(len(df)),
        "severity_counts": severity_counts,
        "event_type_counts": event_type_counts,
        "status_counts": status_counts,
        "unique_ip_count": int(unique_ip_count),
        "top_ips": top_ips,
        "log_formats": log_formats,
    }


# --------------------------------------------------------------------------- #
# Tool 2: Threat Classification Tool
# --------------------------------------------------------------------------- #

def classify_threats(df: pd.DataFrame, log_summary: dict) -> dict:
    """
    Compute an overall threat score (0-100) and classify individual
    threat types based on severity distribution and suspicious behavior
    heuristics.

    Args:
        df: The normalized log DataFrame.
        log_summary: Output of `summarize_logs()`.

    Returns:
        A dict with keys: threat_score (int), severity_counts (dict),
        threat_types (dict), suspicious_ips (DataFrame), suspicious_users (DataFrame).
    """
    settings = get_settings()

    if df is None or df.empty:
        return {
            "threat_score": 0,
            "severity_counts": {},
            "threat_types": {},
            "suspicious_ips": pd.DataFrame(columns=["ip_address", "failed_attempts", "risk_level"]),
            "suspicious_users": pd.DataFrame(columns=["username", "failed_attempts", "risk_level"]),
        }

    severity_counts = log_summary["severity_counts"]
    total = log_summary["total_entries"] or 1

    weight_map = {"Low": 1, "Medium": 3, "High": 7, "Critical": 12}
    weighted_sum = sum(weight_map.get(sev, 1) * cnt for sev, cnt in severity_counts.items())
    max_possible = weight_map["Critical"] * total
    raw_score = (weighted_sum / max_possible) * 100 if max_possible else 0
    threat_score = int(min(100, round(raw_score)))

    # Threat "types" derived from event_type free text, bucketed into
    # recognizable categories for charting.
    def bucket_event(event_type: str) -> str:
        e = event_type.lower()
        if "login" in e or "logon" in e or "ssh" in e:
            return "Authentication Attack"
        if "firewall" in e:
            return "Network Intrusion Attempt"
        if "http" in e:
            return "Web Application Attack"
        if "privilege" in e or "group" in e:
            return "Privilege Escalation"
        if "account created" in e:
            return "Unauthorized Account Activity"
        if "audit log cleared" in e:
            return "Anti-Forensics / Log Tampering"
        return "Other / Reconnaissance"

    threat_types = df["event_type"].apply(bucket_event).value_counts().to_dict()

    # Suspicious IPs: failed attempts >= brute_force_threshold
    failed_df = df[df["status"] == "Failed"]
    ip_counts = (
        failed_df[failed_df["ip_address"] != "N/A"]["ip_address"]
        .value_counts()
        .reset_index()
    )
    ip_counts.columns = ["ip_address", "failed_attempts"]
    ip_counts = ip_counts[ip_counts["failed_attempts"] >= 1]
    ip_counts["risk_level"] = ip_counts["failed_attempts"].apply(
        lambda c: "Critical" if c >= settings.brute_force_threshold * 2
        else "High" if c >= settings.brute_force_threshold
        else "Medium"
    )
    suspicious_ips = ip_counts.sort_values("failed_attempts", ascending=False).reset_index(drop=True)

    # Suspicious users: failed logins by username
    user_counts = (
        failed_df[failed_df["username"].notna() & (failed_df["username"] != "N/A")]["username"]
        .value_counts()
        .reset_index()
    )
    user_counts.columns = ["username", "failed_attempts"]
    user_counts["risk_level"] = user_counts["failed_attempts"].apply(
        lambda c: "Critical" if c >= settings.brute_force_threshold * 2
        else "High" if c >= settings.brute_force_threshold
        else "Medium"
    )
    suspicious_users = user_counts.sort_values("failed_attempts", ascending=False).reset_index(drop=True)

    return {
        "threat_score": threat_score,
        "severity_counts": severity_counts,
        "threat_types": threat_types,
        "suspicious_ips": suspicious_ips,
        "suspicious_users": suspicious_users,
    }


# --------------------------------------------------------------------------- #
# Tool 3: MITRE ATT&CK Mapping Tool
# --------------------------------------------------------------------------- #

def map_mitre_techniques(df: pd.DataFrame, max_mappings: int = 50) -> list[dict]:
    """
    Map each log row to a MITRE ATT&CK technique (where applicable) using
    the rule-based mapper in `mitre.py`, deduplicating identical
    (technique, ip) evidence pairs and capping total output size.

    Args:
        df: The normalized log DataFrame.
        max_mappings: Maximum number of unique mappings to return.

    Returns:
        A list of dicts: {id, technique, tactic, description, evidence}.
    """
    if df is None or df.empty:
        return []

    seen: set[tuple[str, str]] = set()
    mappings: list[dict] = []

    for _, row in df.iterrows():
        technique = map_event_to_technique(row.get("event_type", ""), row.get("status", ""), row.get("severity", ""))
        if technique is None:
            continue

        key = (technique["id"], str(row.get("ip_address", "N/A")))
        if key in seen:
            continue
        seen.add(key)

        mappings.append(
            {
                **technique,
                "evidence": (
                    f"{row.get('event_type', 'Event')} from "
                    f"{row.get('ip_address', 'unknown IP')} "
                    f"(user: {row.get('username', 'N/A')}, status: {row.get('status', 'N/A')})"
                ),
            }
        )
        if len(mappings) >= max_mappings:
            break

    return mappings


# --------------------------------------------------------------------------- #
# Tool 4: Incident Recommendation Tool
# --------------------------------------------------------------------------- #

def generate_recommendations(
    threat_score: int,
    threat_types: dict,
    suspicious_ips: pd.DataFrame,
    suspicious_users: pd.DataFrame,
    mitre_mappings: list[dict],
) -> list[dict]:
    """
    Generate incident response recommendations. Attempts an LLM-driven
    (Gemini) recommendation set first; falls back to deterministic
    rule-based recommendations if the LLM call fails or returns invalid JSON.

    Args:
        threat_score: Overall computed threat score (0-100).
        threat_types: Dict of threat-type -> count.
        suspicious_ips: DataFrame of suspicious IPs.
        suspicious_users: DataFrame of suspicious users.
        mitre_mappings: List of MITRE technique mapping dicts.

    Returns:
        A list of recommendation dicts: action, priority, reason, target, steps.
    """
    top_ips = suspicious_ips.head(5)["ip_address"].tolist() if not suspicious_ips.empty else []
    top_users = suspicious_users.head(5)["username"].tolist() if not suspicious_users.empty else []
    technique_names = list({m["technique"] for m in mitre_mappings}) if mitre_mappings else []

    try:
        llm = get_llm()
        prompt = format_incident_response_prompt(
            threat_score=threat_score,
            threat_types=json.dumps(threat_types),
            suspicious_ips=json.dumps(top_ips),
            suspicious_users=json.dumps(top_users),
            mitre_techniques=json.dumps(technique_names),
        )
        response = llm.invoke(prompt)
        content = response.content if hasattr(response, "content") else str(response)
        recommendations = _parse_json_recommendations(content)
        if recommendations:
            return recommendations
        logger.warning("LLM returned no parseable recommendations; using fallback.")
    except Exception as exc:  # noqa: BLE001
        logger.error("LLM recommendation generation failed, using fallback: %s", exc)

    return _fallback_recommendations(threat_score, top_ips, top_users, technique_names)


def _parse_json_recommendations(content: str) -> Optional[list[dict]]:
    """Extract and parse a JSON array of recommendations from LLM output."""
    cleaned = re.sub(r"```json|```", "", content).strip()
    try:
        parsed = json.loads(cleaned)
        if isinstance(parsed, list):
            return parsed
    except json.JSONDecodeError:
        match = re.search(r"\[.*\]", cleaned, re.DOTALL)
        if match:
            try:
                parsed = json.loads(match.group(0))
                if isinstance(parsed, list):
                    return parsed
            except json.JSONDecodeError:
                pass
    return None


def _fallback_recommendations(
    threat_score: int,
    top_ips: list[str],
    top_users: list[str],
    technique_names: list[str],
) -> list[dict]:
    """Deterministic, rule-based recommendations used if the LLM is unavailable."""
    recs: list[dict] = []

    for ip in top_ips[:3]:
        recs.append(
            {
                "action": f"Block IP {ip}",
                "priority": "Critical" if threat_score >= 80 else "High",
                "reason": f"IP {ip} triggered repeated failed authentication attempts.",
                "target": ip,
                "steps": "Add a deny rule at the perimeter firewall; monitor for related subnets.",
            }
        )

    for user in top_users[:2]:
        recs.append(
            {
                "action": f"Reset Password for {user}",
                "priority": "High",
                "reason": f"Account '{user}' was targeted by multiple failed login attempts.",
                "target": user,
                "steps": "Force password reset and enable MFA for this account immediately.",
            }
        )

    if "Brute Force" in technique_names:
        recs.append(
            {
                "action": "Enable MFA",
                "priority": "High",
                "reason": "Brute force activity detected against authentication endpoints.",
                "target": "Authentication service",
                "steps": "Enforce multi-factor authentication for all privileged and remote accounts.",
            }
        )

    recs.append(
        {
            "action": "Review Firewall Rules",
            "priority": "Medium" if threat_score < 60 else "High",
            "reason": "Anomalous network traffic patterns observed in the analyzed logs.",
            "target": "Perimeter firewall",
            "steps": "Audit current allow/deny rules and tighten access to sensitive services.",
        }
    )

    if threat_score >= 70:
        recs.append(
            {
                "action": "Patch Server",
                "priority": "Critical",
                "reason": "High threat score indicates potential active exploitation attempts.",
                "target": "Affected servers",
                "steps": "Apply latest security patches and restart affected services during a maintenance window.",
            }
        )

    return recs[:6]


# --------------------------------------------------------------------------- #
# Tool 5: PDF Generator Tool (delegator)
# --------------------------------------------------------------------------- #

def trigger_pdf_generation(generator_fn: Callable[..., bytes], **kwargs) -> bytes:
    """
    Thin wrapper that invokes the PDF report generator (implemented in
    `report.py`). Kept here so the LangGraph agent can treat report
    generation as a uniform "tool" alongside the other four.

    Args:
        generator_fn: The `generate_pdf_report` callable from `report.py`.
        **kwargs: Forwarded arguments (analysis_result, raw_df, etc.).

    Returns:
        Raw PDF bytes.
    """
    return generator_fn(**kwargs)
