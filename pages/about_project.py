"""Page 8: About Project, Provenance, Ethics & Limitations."""

import streamlit as st

from src.ui_components import load_provenance_text, render_header


def render() -> None:
    render_header("About CityCare — Provenance, Ethics & Limitations")

    st.markdown(
        """
        <div class="info-card">
            <h3 style="color:#00D4FF; margin-top:0;">1. How CityCare Addresses Sustainable Cities (UN SDG 11)</h3>
            <p>
                Rapid urbanization strains roads, drainage networks, street lighting, and sanitation services.
                CityCare transforms historical municipal 311 service requests into proactive intelligence—helping
                city agencies anticipate demand spikes, route complaints faster, and target high-maintenance zones.
            </p>
        </div>
        <div class="info-card">
            <h3 style="color:#00D4FF; margin-top:0;">2. How ML Helps Urban Maintenance Planning</h3>
            <ul>
                <li><strong>Demand Prediction (Member 1):</strong> Forecasts daily borough request volume so crews and equipment can be allocated proactively.</li>
                <li><strong>Complaint Classification (Member 2):</strong> Categorizes incoming structured requests into Roads, Drainage, Streetlights, Waste, or Other for faster departmental triage.</li>
                <li><strong>Pattern Clustering (Member 3):</strong> Groups Borough × Location Type zones by workload, backlog, and repair duration to guide long-term infrastructure investment.</li>
            </ul>
        </div>
        <div class="info-card">
            <h3 style="color:#00D4FF; margin-top:0;">3. Ethical Considerations, Bias & Limitations</h3>
            <ul>
                <li><strong>Historical Reporting Bias:</strong> 311 data captures complaints reported by residents, which can under-represent neighborhoods with lower civic reporting rates.</li>
                <li><strong>Geographic Limitations (NYC Only):</strong> All data comes from New York City (NYC 311 Open Data). Results and patterns reflect NYC infrastructure and must <strong>not</strong> be interpreted as measurements for Indian or other non-NYC cities.</li>
                <li><strong>Decision-Support Estimates:</strong> Predictions are statistical estimates intended to assist urban planners—they are not guaranteed maintenance outcomes or automated dispatch orders.</li>
                <li><strong>Privacy Protection:</strong> Free-text complaint descriptions and personal/address identifiers are excluded from all modeling pipelines.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown("### Data Provenance Report")
    st.markdown(load_provenance_text())
