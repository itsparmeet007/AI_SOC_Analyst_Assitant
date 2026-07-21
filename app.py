"""
app.py
======
AI-Powered SOC Analyst Assistant — Streamlit Frontend.

This is the main entry point of the application. It provides a professional,
interactive dashboard that lets a security analyst upload raw log files
(TXT / CSV / LOG), triggers an AI-driven LangGraph agent to parse and analyze
the logs, and renders the results (threat scores, MITRE ATT&CK mapping,
suspicious IP/user tables, timelines, charts, recommendations, and a
downloadable PDF report).

Run with:
    streamlit run app.py

Author: AI SOC Assistant Team
"""

from __future__ import annotations

import io
import logging
import traceback
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from agent import build_soc_graph, run_soc_agent
from config import get_settings
from mitre import get_mitre_summary_table
from parser import parse_log_file
from report import generate_pdf_report
from utils import (
    dataframe_to_csv_bytes,
    ensure_directories,
    get_logger,
    human_readable_size,
    validate_uploaded_file,
)

# --------------------------------------------------------------------------- #
# App configuration & logging
# --------------------------------------------------------------------------- #

logger = get_logger(__name__)
settings = get_settings()
ensure_directories([settings.reports_dir, settings.logs_dir])

st.set_page_config(
    page_title="AI SOC Analyst Assistant",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------- #
# Custom CSS — professional, dark-theme compatible styling
# --------------------------------------------------------------------------- #

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        padding-bottom: 0.2rem;
    }
    .sub-header {
        color: #9CA3AF;
        font-size: 1rem;
        margin-bottom: 1.5rem;
    }
    .metric-card {
        border-radius: 12px;
        padding: 1rem;
        border: 1px solid rgba(128, 128, 128, 0.25);
    }
    .threat-badge-critical {
        background-color: #7f1d1d;
        color: #fecaca;
        padding: 4px 12px;
        border-radius: 8px;
        font-weight: 600;
    }
    .threat-badge-high {
        background-color: #92400e;
        color: #fde68a;
        padding: 4px 12px;
        border-radius: 8px;
        font-weight: 600;
    }
    .threat-badge-medium {
        background-color: #854d0e;
        color: #fef08a;
        padding: 4px 12px;
        border-radius: 8px;
        font-weight: 600;
    }
    .threat-badge-low {
        background-color: #14532d;
        color: #bbf7d0;
        padding: 4px 12px;
        border-radius: 8px;
        font-weight: 600;
    }
    .section-divider {
        margin-top: 1rem;
        margin-bottom: 1rem;
        border-top: 1px solid rgba(128, 128, 128, 0.2);
    }
    footer {visibility: hidden;}
</style>
"""

st.markdown(CUSTOM_CSS, unsafe_allow_html=True)


# --------------------------------------------------------------------------- #
# Session state initialization
# --------------------------------------------------------------------------- #

def init_session_state() -> None:
    """Initialize all Streamlit session_state keys used across the app."""
    defaults: dict[str, Any] = {
        "raw_df": None,
        "analysis_result": None,
        "pdf_bytes": None,
        "uploaded_file_name": None,
        "analysis_timestamp": None,
        "agent_error": None,
    }
    for key, value in defaults.items():
        if key not in st.session_state:
            st.session_state[key] = value


init_session_state()


def reset_app_state() -> None:
    """Clear all session state — used by the Reset button."""
    for key in list(st.session_state.keys()):
        del st.session_state[key]
    init_session_state()


# --------------------------------------------------------------------------- #
# Sidebar — file upload & controls
# --------------------------------------------------------------------------- #

with st.sidebar:
    st.markdown("## 🛡️ SOC Assistant")
    st.markdown("AI-powered log analysis & threat intelligence")
    st.markdown("---")

    st.markdown("### 📁 Upload Logs")
    uploaded_file = st.file_uploader(
        "Upload a security log file",
        type=["txt", "csv", "log"],
        help="Supported: Apache, SSH, Firewall, Windows Event logs, or CSV exports.",
    )

    if uploaded_file is not None:
        st.caption(
            f"**{uploaded_file.name}** ({human_readable_size(uploaded_file.size)})"
        )

    st.markdown("---")
    st.markdown("### ⚙️ Actions")

    analyze_clicked = st.button(
        "🔍 Analyze Logs", use_container_width=True, type="primary"
    )
    generate_report_clicked = st.button(
        "📄 Generate Report", use_container_width=True
    )
    reset_clicked = st.button("♻️ Reset", use_container_width=True)

    st.markdown("---")
    if st.session_state.get("pdf_bytes"):
        st.download_button(
            label="⬇️ Download PDF Report",
            data=st.session_state["pdf_bytes"],
            file_name=f"SOC_Report_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    st.markdown("---")
    api_key_status = "🟢 Connected" if settings.google_api_key else "🔴 Missing"
    st.caption(f"Gemini API Key: {api_key_status}")
    st.caption("Model: gemini-2.5-flash")

if reset_clicked:
    reset_app_state()
    st.rerun()

# --------------------------------------------------------------------------- #
# Header
# --------------------------------------------------------------------------- #

st.markdown('<div class="main-header">🛡️ AI-Powered SOC Analyst Assistant</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Automated threat detection, MITRE ATT&CK mapping, '
    "and incident response recommendations powered by Gemini + LangGraph</div>",
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------- #
# Analyze Logs action
# --------------------------------------------------------------------------- #

if analyze_clicked:
    if uploaded_file is None:
        st.warning("⚠️ Please upload a log file before analyzing.")
    else:
        try:
            validate_uploaded_file(uploaded_file)
            with st.status("Running SOC analysis pipeline...", expanded=True) as status:
                st.write("📥 Parsing uploaded log file...")
                file_bytes = uploaded_file.getvalue()
                df = parse_log_file(file_bytes, uploaded_file.name)

                if df.empty:
                    status.update(label="No log entries could be parsed.", state="error")
                    st.error(
                        "❌ No valid log entries were found. Please check the file "
                        "format matches one of the supported log types."
                    )
                else:
                    st.session_state["raw_df"] = df
                    st.write(f"✅ Parsed {len(df)} log entries.")

                    st.write("🤖 Running LangGraph ReAct agent (Gemini 2.5 Flash)...")
                    progress = st.progress(0, text="Initializing agent graph...")

                    def progress_callback(step: str, pct: int) -> None:
                        progress.progress(pct, text=step)

                    result = run_soc_agent(df, progress_callback=progress_callback)
                    progress.progress(100, text="Analysis complete.")

                    st.session_state["analysis_result"] = result
                    st.session_state["uploaded_file_name"] = uploaded_file.name
                    st.session_state["analysis_timestamp"] = datetime.now()
                    st.session_state["agent_error"] = None
                    status.update(label="Analysis complete ✅", state="complete")
        except Exception as exc:  # noqa: BLE001
            logger.error("Analysis failed: %s\n%s", exc, traceback.format_exc())
            st.session_state["agent_error"] = str(exc)
            st.error(f"❌ Analysis failed: {exc}")

if st.session_state.get("agent_error"):
    st.error(f"Last error: {st.session_state['agent_error']}")

# --------------------------------------------------------------------------- #
# Main Dashboard
# --------------------------------------------------------------------------- #

result = st.session_state.get("analysis_result")
raw_df: Optional[pd.DataFrame] = st.session_state.get("raw_df")

if result is None:
    st.info(
        "👋 Upload a log file from the sidebar and click **Analyze Logs** to begin. "
        "Sample logs are available in the `logs/` directory (`sample.log`, "
        "`sample2.log`, `sample3.log`)."
    )
else:
    threat_score = result.get("threat_score", 0)
    severity_counts = result.get("severity_counts", {})
    threat_types = result.get("threat_types", {})
    mitre_mappings = result.get("mitre_mappings", [])
    suspicious_ips = result.get("suspicious_ips", pd.DataFrame())
    suspicious_users = result.get("suspicious_users", pd.DataFrame())
    timeline_df = result.get("timeline_df", pd.DataFrame())
    recommendations = result.get("recommendations", [])
    executive_summary = result.get("executive_summary", "")
    threat_summary_text = result.get("threat_summary", "")

    # ---- Top-level metrics -------------------------------------------------
    col1, col2, col3, col4 = st.columns(4)

    def score_badge(score: int) -> str:
        if score >= 80:
            return "critical"
        if score >= 60:
            return "high"
        if score >= 30:
            return "medium"
        return "low"

    badge_class = score_badge(threat_score)
    with col1:
        st.metric("Overall Threat Score", f"{threat_score}/100")
        st.markdown(
            f'<span class="threat-badge-{badge_class}">{badge_class.upper()}</span>',
            unsafe_allow_html=True,
        )
    with col2:
        st.metric("Total Log Entries", len(raw_df) if raw_df is not None else 0)
    with col3:
        st.metric("Critical/High Events", severity_counts.get("Critical", 0) + severity_counts.get("High", 0))
    with col4:
        st.metric("MITRE Techniques Detected", len(mitre_mappings))

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    # ---- Tabs ---------------------------------------------------------------
    tabs = st.tabs(
        [
            "📋 Executive Summary",
            "📊 Threat Analysis",
            "🎯 MITRE ATT&CK",
            "🌐 Suspicious Activity",
            "📈 Timeline",
            "🚨 Recommendations",
        ]
    )

    # Executive Summary tab
    with tabs[0]:
        st.subheader("Executive Summary")
        st.write(executive_summary or "No executive summary generated.")
        with st.expander("📄 Raw Threat Summary"):
            st.write(threat_summary_text or "N/A")
        with st.expander("🗂️ Parsed Log Data (first 200 rows)"):
            if raw_df is not None:
                st.dataframe(raw_df.head(200), use_container_width=True)

    # Threat Analysis tab
    with tabs[1]:
        st.subheader("Threat Severity Breakdown")
        chart_col1, chart_col2 = st.columns(2)
        with chart_col1:
            if severity_counts:
                fig_pie = px.pie(
                    names=list(severity_counts.keys()),
                    values=list(severity_counts.values()),
                    title="Threat Severity Distribution",
                    color=list(severity_counts.keys()),
                    color_discrete_map={
                        "Critical": "#dc2626",
                        "High": "#f97316",
                        "Medium": "#eab308",
                        "Low": "#22c55e",
                    },
                    hole=0.4,
                )
                st.plotly_chart(fig_pie, use_container_width=True)
            else:
                st.info("No severity data available.")
        with chart_col2:
            if threat_types:
                fig_bar = px.bar(
                    x=list(threat_types.keys()),
                    y=list(threat_types.values()),
                    title="Threat Types Detected",
                    labels={"x": "Threat Type", "y": "Count"},
                    color=list(threat_types.values()),
                    color_continuous_scale="Reds",
                )
                st.plotly_chart(fig_bar, use_container_width=True)
            else:
                st.info("No threat type data available.")

    # MITRE ATT&CK tab
    with tabs[2]:
        st.subheader("MITRE ATT&CK Framework Mapping")
        mitre_table = get_mitre_summary_table(mitre_mappings)
        if not mitre_table.empty:
            st.dataframe(mitre_table, use_container_width=True, hide_index=True)

            # Technique frequency chart
            technique_counts = mitre_table["Technique"].value_counts().reset_index()
            technique_counts.columns = ["Technique", "Count"]
            fig_mitre = px.bar(
                technique_counts,
                x="Count",
                y="Technique",
                orientation="h",
                title="MITRE Technique Frequency",
                color="Count",
                color_continuous_scale="Oranges",
            )
            st.plotly_chart(fig_mitre, use_container_width=True)
        else:
            st.info("No MITRE ATT&CK techniques were mapped for this dataset.")

    # Suspicious Activity tab
    with tabs[3]:
        st.subheader("Suspicious IP Addresses")
        if isinstance(suspicious_ips, pd.DataFrame) and not suspicious_ips.empty:
            st.dataframe(suspicious_ips, use_container_width=True, hide_index=True)
            st.download_button(
                "⬇️ Download Suspicious IPs (CSV)",
                data=dataframe_to_csv_bytes(suspicious_ips),
                file_name="suspicious_ips.csv",
                mime="text/csv",
            )
        else:
            st.info("No suspicious IP addresses detected.")

        st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

        st.subheader("Top Suspicious Users")
        if isinstance(suspicious_users, pd.DataFrame) and not suspicious_users.empty:
            st.dataframe(suspicious_users, use_container_width=True, hide_index=True)
            fig_users = px.bar(
                suspicious_users.head(10),
                x="username" if "username" in suspicious_users.columns else suspicious_users.columns[0],
                y="failed_attempts" if "failed_attempts" in suspicious_users.columns else suspicious_users.columns[-1],
                title="Top Suspicious Users by Failed Attempts",
                color_discrete_sequence=["#dc2626"],
            )
            st.plotly_chart(fig_users, use_container_width=True)
        else:
            st.info("No suspicious user activity detected.")

    # Timeline tab
    with tabs[4]:
        st.subheader("Attack Timeline")
        if isinstance(timeline_df, pd.DataFrame) and not timeline_df.empty:
            fig_timeline = px.line(
                timeline_df,
                x="timestamp",
                y="event_count",
                color="severity" if "severity" in timeline_df.columns else None,
                title="Events Over Time",
                markers=True,
            )
            st.plotly_chart(fig_timeline, use_container_width=True)
        else:
            st.info("No timeline data available (timestamps could not be parsed).")

    # Recommendations tab
    with tabs[5]:
        st.subheader("Incident Response Recommendations")
        if recommendations:
            for i, rec in enumerate(recommendations, start=1):
                priority = rec.get("priority", "Medium")
                icon = {"Critical": "🔴", "High": "🟠", "Medium": "🟡", "Low": "🟢"}.get(priority, "⚪")
                with st.expander(f"{icon} {i}. {rec.get('action', 'Action')} — Priority: {priority}"):
                    st.write(f"**Reason:** {rec.get('reason', 'N/A')}")
                    st.write(f"**Target:** {rec.get('target', 'N/A')}")
                    st.write(f"**Steps:** {rec.get('steps', 'N/A')}")
        else:
            st.info("No recommendations generated.")

# --------------------------------------------------------------------------- #
# Generate Report action
# --------------------------------------------------------------------------- #

if generate_report_clicked:
    if st.session_state.get("analysis_result") is None:
        st.warning("⚠️ Please analyze logs before generating a report.")
    else:
        try:
            with st.spinner("Generating professional PDF report..."):
                pdf_bytes = generate_pdf_report(
                    analysis_result=st.session_state["analysis_result"],
                    raw_df=st.session_state["raw_df"],
                    source_file_name=st.session_state.get("uploaded_file_name", "unknown"),
                    generated_at=st.session_state.get("analysis_timestamp", datetime.now()),
                )
                st.session_state["pdf_bytes"] = pdf_bytes
            st.success("✅ PDF report generated! Use the sidebar to download it.")
        except Exception as exc:  # noqa: BLE001
            logger.error("Report generation failed: %s\n%s", exc, traceback.format_exc())
            st.error(f"❌ Report generation failed: {exc}")

# --------------------------------------------------------------------------- #
# Footer
# --------------------------------------------------------------------------- #

st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
st.caption(
    "AI-Powered SOC Analyst Assistant · Built with Streamlit, LangGraph & Gemini 2.5 Flash · "
    f"© {datetime.now().year}"
)
