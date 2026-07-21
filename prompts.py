"""
prompts.py
==========
Centralized prompt templates for every Gemini LLM call made by the
AI SOC Analyst Assistant. Keeping prompts in one module makes them easy
to audit, version, and tune independently of the agent logic.
"""

from __future__ import annotations

SYSTEM_PROMPT = """You are an expert Security Operations Center (SOC) Analyst \
with 15+ years of experience in threat detection, incident response, and \
digital forensics. You communicate findings the way a senior analyst would \
brief a CISO: precise, evidence-based, and free of unnecessary jargon. You \
never invent facts that are not supported by the provided log data. When \
uncertain, you state your confidence level explicitly."""


THREAT_ANALYSIS_PROMPT_TEMPLATE = """You are analyzing a batch of parsed security \
log entries. Below is a statistical summary of the dataset (not the raw logs):

Total entries: {total_entries}
Severity breakdown: {severity_counts}
Event type breakdown: {event_type_counts}
Failed vs successful actions: {status_counts}
Unique IP addresses involved: {unique_ip_count}
Top offending IPs (IP: failed-attempt count): {top_ips}
Detected log formats: {log_formats}

Write a concise (150-250 word) THREAT SUMMARY for a SOC analyst covering:
1. The overall nature of activity observed (normal vs anomalous).
2. The most concerning patterns (e.g. brute force, scanning, privilege abuse).
3. Which IPs/users represent the highest risk and why.

Be factual and reference the statistics given. Do not fabricate specific \
timestamps or details not present in the summary above."""


MITRE_PROMPT_TEMPLATE = """Given the following list of MITRE ATT&CK techniques \
that were already mapped programmatically from the log data:

{technique_list}

Write a brief (100-150 word) narrative explaining how these techniques \
likely relate to each other as part of a single attack chain or campaign, \
if such a relationship is plausible. If the techniques appear unrelated or \
too sparse to form a chain, say so honestly instead of speculating."""


INCIDENT_RESPONSE_PROMPT_TEMPLATE = """You are generating incident response \
recommendations for a SOC team based on the following detected threats:

Threat score: {threat_score}/100
Top threat types: {threat_types}
Suspicious IPs: {suspicious_ips}
Suspicious users: {suspicious_users}
MITRE techniques detected: {mitre_techniques}

For each recommendation, provide:
- action: a short imperative action (e.g. "Block IP 203.0.113.5")
- priority: one of Critical/High/Medium/Low
- reason: one sentence justifying the action using the data above
- target: the specific IP, user, or system affected
- steps: 1-2 concrete steps an analyst should take

Return between 3 and 6 recommendations, ordered by priority (most urgent first). \
Respond ONLY with a valid JSON array of objects with keys: \
action, priority, reason, target, steps. No markdown, no commentary, no code fences."""


EXECUTIVE_SUMMARY_PROMPT_TEMPLATE = """Write an EXECUTIVE SUMMARY (120-180 words) \
of a security log analysis, suitable for a non-technical business audience \
(e.g. a CIO or board member). Use the following data:

Threat score: {threat_score}/100
Total log entries analyzed: {total_entries}
Critical/High severity events: {critical_high_count}
Key threat types: {threat_types}
MITRE techniques identified: {mitre_count}
Top recommendation: {top_recommendation}

Structure: 1) what was analyzed, 2) what was found (business impact framing, \
avoid deep technical jargon), 3) the single most important recommended action. \
Keep tone calm, authoritative, and non-alarmist unless the threat score is \
truly critical (80+)."""


REPORT_CONCLUSION_PROMPT_TEMPLATE = """Write a short (60-100 word) CONCLUSION \
paragraph for a SOC incident report given:

Threat score: {threat_score}/100
Number of recommendations issued: {recommendation_count}

The conclusion should reinforce urgency proportional to the threat score and \
state that continuous monitoring should proceed per the recommendations above."""


def format_threat_analysis_prompt(**kwargs) -> str:
    """Fill the threat-analysis prompt template with runtime statistics."""
    return THREAT_ANALYSIS_PROMPT_TEMPLATE.format(**kwargs)


def format_mitre_prompt(**kwargs) -> str:
    """Fill the MITRE narrative prompt template."""
    return MITRE_PROMPT_TEMPLATE.format(**kwargs)


def format_incident_response_prompt(**kwargs) -> str:
    """Fill the incident-response recommendation prompt template."""
    return INCIDENT_RESPONSE_PROMPT_TEMPLATE.format(**kwargs)


def format_executive_summary_prompt(**kwargs) -> str:
    """Fill the executive-summary prompt template."""
    return EXECUTIVE_SUMMARY_PROMPT_TEMPLATE.format(**kwargs)


def format_report_conclusion_prompt(**kwargs) -> str:
    """Fill the report-conclusion prompt template."""
    return REPORT_CONCLUSION_PROMPT_TEMPLATE.format(**kwargs)
