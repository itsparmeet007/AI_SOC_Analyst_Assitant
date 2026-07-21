"""
mitre.py
========
MITRE ATT&CK framework knowledge base and mapping utilities for the
AI SOC Analyst Assistant.

Provides a curated dictionary of common enterprise ATT&CK techniques
relevant to log-based detection, plus helper functions to map detected
behaviors to techniques and to build a display-ready summary table.
"""

from __future__ import annotations

from typing import Optional

import pandas as pd

# --------------------------------------------------------------------------- #
# Curated MITRE ATT&CK technique knowledge base
# (subset most relevant to log/SOC-based detection)
# --------------------------------------------------------------------------- #

MITRE_TECHNIQUES: dict[str, dict[str, str]] = {
    "brute_force": {
        "id": "T1110",
        "technique": "Brute Force",
        "tactic": "Credential Access",
        "description": (
            "Repeated authentication attempts against a service to guess "
            "valid account credentials."
        ),
    },
    "valid_accounts": {
        "id": "T1078",
        "technique": "Valid Accounts",
        "tactic": "Defense Evasion / Persistence / Privilege Escalation",
        "description": (
            "Adversaries use compromised or default credentials to access "
            "systems and blend in with legitimate activity."
        ),
    },
    "account_discovery": {
        "id": "T1087",
        "technique": "Account Discovery",
        "tactic": "Discovery",
        "description": (
            "Attempts to enumerate valid user or system accounts on a "
            "target host or network."
        ),
    },
    "network_scanning": {
        "id": "T1046",
        "technique": "Network Service Discovery",
        "tactic": "Discovery",
        "description": (
            "Scanning of network services/ports to identify exploitable "
            "or accessible services."
        ),
    },
    "exploit_public_app": {
        "id": "T1190",
        "technique": "Exploit Public-Facing Application",
        "tactic": "Initial Access",
        "description": (
            "Exploitation of a weakness in an internet-facing application "
            "(e.g. web server) to gain initial access."
        ),
    },
    "command_and_scripting": {
        "id": "T1059",
        "technique": "Command and Scripting Interpreter",
        "tactic": "Execution",
        "description": (
            "Abuse of command-line or scripting interpreters to execute "
            "commands, scripts, or binaries."
        ),
    },
    "create_account": {
        "id": "T1136",
        "technique": "Create Account",
        "tactic": "Persistence",
        "description": (
            "Creation of new local, domain, or cloud accounts to maintain "
            "access to a compromised environment."
        ),
    },
    "account_manipulation": {
        "id": "T1098",
        "technique": "Account Manipulation",
        "tactic": "Persistence / Privilege Escalation",
        "description": (
            "Modification of account permissions, group memberships, or "
            "credentials to maintain or escalate access."
        ),
    },
    "abuse_elevation": {
        "id": "T1548",
        "technique": "Abuse Elevation Control Mechanism",
        "tactic": "Privilege Escalation / Defense Evasion",
        "description": (
            "Circumvention of controls designed to limit privilege "
            "elevation on a system."
        ),
    },
    "indicator_removal": {
        "id": "T1070",
        "technique": "Indicator Removal",
        "tactic": "Defense Evasion",
        "description": (
            "Deletion or modification of logs/artifacts (e.g. clearing "
            "audit logs) to hide evidence of an intrusion."
        ),
    },
    "firewall_evasion": {
        "id": "T1599",
        "technique": "Network Boundary Bridging",
        "tactic": "Defense Evasion",
        "description": (
            "Circumvention of network boundary devices (firewalls) to "
            "move data or access restricted segments."
        ),
    },
}


def map_event_to_technique(event_type: str, status: str, severity: str) -> Optional[dict[str, str]]:
    """
    Map a single normalized log event onto a MITRE ATT&CK technique using
    rule-based heuristics over its event type, status, and severity.

    Args:
        event_type: The normalized `event_type` field from the parsed log
            (e.g. "SSH Login Attempt", "Firewall BLOCK").
        status: The normalized `status` field ("Success" | "Failed" | ...).
        severity: The normalized `severity` field.

    Returns:
        A technique dict (id, technique, tactic, description) or None if
        no rule matched.
    """
    event_lower = (event_type or "").lower()
    status_lower = (status or "").lower()

    if "login" in event_lower or "logon" in event_lower or "ssh" in event_lower:
        if status_lower == "failed":
            return MITRE_TECHNIQUES["brute_force"]
        if status_lower == "success" and severity in {"Medium", "High", "Critical"}:
            return MITRE_TECHNIQUES["valid_accounts"]

    if "account created" in event_lower or "account_created" in event_lower:
        return MITRE_TECHNIQUES["create_account"]

    if "group" in event_lower or "privilege" in event_lower:
        return MITRE_TECHNIQUES["account_manipulation"]

    if "special privileges" in event_lower:
        return MITRE_TECHNIQUES["abuse_elevation"]

    if "audit log cleared" in event_lower:
        return MITRE_TECHNIQUES["indicator_removal"]

    if "firewall" in event_lower:
        return MITRE_TECHNIQUES["firewall_evasion"]

    if "http" in event_lower and status_lower == "failed":
        return MITRE_TECHNIQUES["exploit_public_app"]

    if "generic" in event_lower and severity in {"High", "Critical"}:
        return MITRE_TECHNIQUES["command_and_scripting"]

    if "discovery" in event_lower or "scan" in event_lower:
        return MITRE_TECHNIQUES["network_scanning"]

    return None


def get_mitre_summary_table(mitre_mappings: list[dict]) -> pd.DataFrame:
    """
    Build a display-ready DataFrame summarizing detected MITRE ATT&CK
    technique mappings.

    Args:
        mitre_mappings: A list of dicts, each containing at least
            `technique`, `tactic`, `id`, `description`, and `evidence`.

    Returns:
        A DataFrame with human-readable columns, or an empty DataFrame
        if `mitre_mappings` is empty.
    """
    if not mitre_mappings:
        return pd.DataFrame(columns=["Technique ID", "Technique", "Tactic", "Description", "Evidence"])

    rows = []
    for mapping in mitre_mappings:
        rows.append(
            {
                "Technique ID": mapping.get("id", "N/A"),
                "Technique": mapping.get("technique", "Unknown"),
                "Tactic": mapping.get("tactic", "Unknown"),
                "Description": mapping.get("description", ""),
                "Evidence": mapping.get("evidence", ""),
            }
        )
    return pd.DataFrame(rows)
