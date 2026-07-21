"""
agent.py
========
LangGraph-based ReAct agent orchestrating the full SOC analysis workflow:

    Parse Logs -> Threat Analysis -> MITRE Mapping -> Incident Recommendation
    -> Generate Final Report (summaries)

Each node updates a shared `AgentState` (LangGraph's message/state passing
mechanism). Reasoning steps (threat summary, executive summary) are produced
by Gemini 2.5 Flash via `langchain_google_genai`; deterministic steps
(scoring, MITRE rule mapping) are produced by the tools in `tools.py`.
"""

from __future__ import annotations

import json
from typing import Callable, Optional, TypedDict

import pandas as pd
from langgraph.graph import END, StateGraph

from prompts import (
    format_executive_summary_prompt,
    format_report_conclusion_prompt,
    format_threat_analysis_prompt,
)
from tools import (
    classify_threats,
    generate_recommendations,
    get_llm,
    map_mitre_techniques,
    summarize_logs,
)
from utils import get_logger

logger = get_logger(__name__)

ProgressCallback = Optional[Callable[[str, int], None]]


class AgentState(TypedDict, total=False):
    """Shared state threaded through every LangGraph node."""

    df: pd.DataFrame
    log_summary: dict
    threat_score: int
    severity_counts: dict
    threat_types: dict
    suspicious_ips: pd.DataFrame
    suspicious_users: pd.DataFrame
    mitre_mappings: list
    recommendations: list
    threat_summary: str
    executive_summary: str
    conclusion: str
    timeline_df: pd.DataFrame


# --------------------------------------------------------------------------- #
# LangGraph nodes
# --------------------------------------------------------------------------- #

def node_parse_logs(state: AgentState) -> AgentState:
    """
    Thought: "I need to understand the shape of this log data before I can
    reason about threats." Action: summarize the parsed DataFrame.
    Observation: statistical log summary.
    """
    df = state["df"]
    log_summary = summarize_logs(df)
    logger.info("Node[parse_logs]: %d entries summarized", log_summary["total_entries"])
    return {**state, "log_summary": log_summary}


def node_threat_analysis(state: AgentState) -> AgentState:
    """
    Thought: "Given the log summary, how severe is this activity overall,
    and which IPs/users look suspicious?" Action: classify_threats tool.
    Observation: threat_score, severity_counts, threat_types, suspicious entities.
    """
    df = state["df"]
    log_summary = state["log_summary"]
    classification = classify_threats(df, log_summary)

    # Build a narrative threat summary via Gemini.
    try:
        llm = get_llm()
        prompt = format_threat_analysis_prompt(
            total_entries=log_summary["total_entries"],
            severity_counts=json.dumps(log_summary["severity_counts"]),
            event_type_counts=json.dumps(log_summary["event_type_counts"]),
            status_counts=json.dumps(log_summary["status_counts"]),
            unique_ip_count=log_summary["unique_ip_count"],
            top_ips=json.dumps(log_summary["top_ips"]),
            log_formats=json.dumps(log_summary["log_formats"]),
        )
        response = llm.invoke(prompt)
        threat_summary = response.content if hasattr(response, "content") else str(response)
    except Exception as exc:  # noqa: BLE001
        logger.error("Threat summary LLM call failed: %s", exc)
        threat_summary = (
            f"Automated summary unavailable ({exc}). Statistical overview: "
            f"{log_summary['total_entries']} entries analyzed, severity "
            f"breakdown: {log_summary['severity_counts']}."
        )

    logger.info("Node[threat_analysis]: score=%d", classification["threat_score"])
    return {
        **state,
        "threat_score": classification["threat_score"],
        "severity_counts": classification["severity_counts"],
        "threat_types": classification["threat_types"],
        "suspicious_ips": classification["suspicious_ips"],
        "suspicious_users": classification["suspicious_users"],
        "threat_summary": threat_summary,
        "timeline_df": _build_timeline(df),
    }


def node_mitre_mapping(state: AgentState) -> AgentState:
    """
    Thought: "Which adversary techniques does this behavior correspond to?"
    Action: map_mitre_techniques tool. Observation: list of technique mappings.
    """
    mitre_mappings = map_mitre_techniques(state["df"])
    logger.info("Node[mitre_mapping]: %d techniques mapped", len(mitre_mappings))
    return {**state, "mitre_mappings": mitre_mappings}


def node_incident_recommendation(state: AgentState) -> AgentState:
    """
    Thought: "Given everything found so far, what should the SOC team do
    right now?" Action: generate_recommendations tool (LLM + fallback).
    Observation: prioritized recommendation list.
    """
    recommendations = generate_recommendations(
        threat_score=state["threat_score"],
        threat_types=state["threat_types"],
        suspicious_ips=state["suspicious_ips"],
        suspicious_users=state["suspicious_users"],
        mitre_mappings=state["mitre_mappings"],
    )
    logger.info("Node[incident_recommendation]: %d recommendations generated", len(recommendations))
    return {**state, "recommendations": recommendations}


def node_generate_report(state: AgentState) -> AgentState:
    """
    Thought: "I now have all findings — summarize them for both technical
    and executive audiences." Action: LLM executive summary + conclusion.
    Observation: final polished narrative fields ready for the dashboard/PDF.
    """
    log_summary = state["log_summary"]
    severity_counts = state["severity_counts"]
    critical_high = severity_counts.get("Critical", 0) + severity_counts.get("High", 0)
    top_recommendation = (
        state["recommendations"][0]["action"] if state.get("recommendations") else "Continue monitoring"
    )

    try:
        llm = get_llm()
        exec_prompt = format_executive_summary_prompt(
            threat_score=state["threat_score"],
            total_entries=log_summary["total_entries"],
            critical_high_count=critical_high,
            threat_types=json.dumps(state["threat_types"]),
            mitre_count=len(state["mitre_mappings"]),
            top_recommendation=top_recommendation,
        )
        exec_response = llm.invoke(exec_prompt)
        executive_summary = exec_response.content if hasattr(exec_response, "content") else str(exec_response)
    except Exception as exc:  # noqa: BLE001
        logger.error("Executive summary LLM call failed: %s", exc)
        executive_summary = (
            f"Analysis of {log_summary['total_entries']} log entries yielded an "
            f"overall threat score of {state['threat_score']}/100. "
            f"{critical_high} critical/high severity events were identified. "
            f"Top recommended action: {top_recommendation}."
        )

    try:
        llm = get_llm()
        conclusion_prompt = format_report_conclusion_prompt(
            threat_score=state["threat_score"],
            recommendation_count=len(state.get("recommendations", [])),
        )
        conclusion_response = llm.invoke(conclusion_prompt)
        conclusion = conclusion_response.content if hasattr(conclusion_response, "content") else str(conclusion_response)
    except Exception as exc:  # noqa: BLE001
        logger.error("Conclusion LLM call failed: %s", exc)
        conclusion = (
            f"The environment scored {state['threat_score']}/100. "
            f"{len(state.get('recommendations', []))} recommendations were issued "
            "and should be actioned promptly. Continuous monitoring is advised."
        )

    logger.info("Node[generate_report]: final summaries produced")
    return {**state, "executive_summary": executive_summary, "conclusion": conclusion}


def _build_timeline(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate events per hour (with severity breakdown) for the timeline chart."""
    if df is None or df.empty or "timestamp" not in df.columns:
        return pd.DataFrame(columns=["timestamp", "event_count", "severity"])

    valid = df.dropna(subset=["timestamp"]).copy()
    if valid.empty:
        return pd.DataFrame(columns=["timestamp", "event_count", "severity"])

    valid["timestamp_hour"] = valid["timestamp"].dt.floor("h")
    grouped = (
        valid.groupby(["timestamp_hour", "severity"])
        .size()
        .reset_index(name="event_count")
        .rename(columns={"timestamp_hour": "timestamp"})
        .sort_values("timestamp")
    )
    return grouped


# --------------------------------------------------------------------------- #
# Graph construction & public entry point
# --------------------------------------------------------------------------- #

def build_soc_graph():
    """
    Construct and compile the LangGraph StateGraph implementing the
    ReAct SOC analysis workflow.

    Returns:
        A compiled LangGraph runnable graph.
    """
    graph = StateGraph(AgentState)

    graph.add_node("parse_logs", node_parse_logs)
    graph.add_node("threat_analysis", node_threat_analysis)
    graph.add_node("mitre_mapping", node_mitre_mapping)
    graph.add_node("incident_recommendation", node_incident_recommendation)
    graph.add_node("generate_report", node_generate_report)

    graph.set_entry_point("parse_logs")
    graph.add_edge("parse_logs", "threat_analysis")
    graph.add_edge("threat_analysis", "mitre_mapping")
    graph.add_edge("mitre_mapping", "incident_recommendation")
    graph.add_edge("incident_recommendation", "generate_report")
    graph.add_edge("generate_report", END)

    return graph.compile()


_compiled_graph = None


def run_soc_agent(df: pd.DataFrame, progress_callback: ProgressCallback = None) -> dict:
    """
    Execute the full SOC ReAct workflow against a parsed log DataFrame.

    Args:
        df: The normalized log DataFrame (from `parser.parse_log_file`).
        progress_callback: Optional callable `(step_label: str, pct: int) -> None`
            invoked as the workflow progresses, used to drive the Streamlit
            progress bar.

    Returns:
        A dict containing every field needed by the dashboard and PDF report:
        threat_score, severity_counts, threat_types, mitre_mappings,
        suspicious_ips, suspicious_users, timeline_df, recommendations,
        executive_summary, threat_summary, conclusion.
    """
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_soc_graph()

    steps = [
        ("Parsing & summarizing logs...", 15),
        ("Running threat classification...", 40),
        ("Mapping MITRE ATT&CK techniques...", 60),
        ("Generating incident recommendations...", 80),
        ("Compiling final report summaries...", 100),
    ]

    def notify(idx: int) -> None:
        if progress_callback and idx < len(steps):
            label, pct = steps[idx]
            progress_callback(label, pct)

    notify(0)
    initial_state: AgentState = {"df": df}

    final_state: AgentState = {}
    for i, step_output in enumerate(_compiled_graph.stream(initial_state)):
        # `stream` yields {node_name: partial_state} per step.
        for node_name, node_state in step_output.items():
            final_state.update(node_state)
        notify(min(i + 1, len(steps) - 1))

    return {
        "threat_score": final_state.get("threat_score", 0),
        "severity_counts": final_state.get("severity_counts", {}),
        "threat_types": final_state.get("threat_types", {}),
        "mitre_mappings": final_state.get("mitre_mappings", []),
        "suspicious_ips": final_state.get("suspicious_ips", pd.DataFrame()),
        "suspicious_users": final_state.get("suspicious_users", pd.DataFrame()),
        "timeline_df": final_state.get("timeline_df", pd.DataFrame()),
        "recommendations": final_state.get("recommendations", []),
        "executive_summary": final_state.get("executive_summary", ""),
        "threat_summary": final_state.get("threat_summary", ""),
        "conclusion": final_state.get("conclusion", ""),
    }
