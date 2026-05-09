"""
SurgiBrief
src/dashboard/app.py

Streamlit dashboard — interactive pre-operative
intelligence suite.

Four pages:
  1. New Case     — input case data and run pipeline
  2. Risk Report  — complexity score and risk flags
  3. OR Briefing  — WHO checklist and briefing document
  4. Case History — browse saved cases

Author: S Xie
"""

import sys
import os
import json
import glob
from pathlib import Path
from datetime import datetime

import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)
))))

from src.core.model_client import load_config, get_client
from src.core.schemas import (
    PatientProfile, ProcedureDetails,
    DeformityParameters, ImplantPlan, SurgicalCase,
    RiskReport, ORBriefing,
)
from src.core.case_generator import IMPLANT_SYSTEMS
from src.risk.scoring_engine import score_case
from src.risk.analyser import analyse_case, save_risk_report
from src.briefing.generator import (
    generate_briefing,
    save_briefing_json,
    save_briefing_markdown,
)

# ── Page Config ───────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="SurgiBrief",
    page_icon="🦴",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Paths ─────────────────────────────────────────────────────────────────────

CASES_DIR     = Path("data/cases")
REPORTS_DIR   = Path("data/reports")
BRIEFINGS_DIR = Path("data/briefings")

# ── CSS ───────────────────────────────────────────────────────────────────────

CUSTOM_CSS = """
<style>
    .main-header {
        font-size: 2rem;
        font-weight: 700;
        color: #1f4e79;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1rem;
        color: #555;
        margin-bottom: 1.5rem;
    }
    .risk-card {
        background: #e8f0fe;
        border-left: 4px solid #1f4e79;
        padding: 14px 18px;
        border-radius: 4px;
        margin-bottom: 10px;
        color: #1a1a2e;
        line-height: 1.6;
    }
    .flag-critical {
        background: #f8d7da;
        border-left: 4px solid #dc3545;
        padding: 10px 14px;
        border-radius: 4px;
        margin-bottom: 6px;
        color: #721c24;
    }
    .flag-high {
        background: #fde8d0;
        border-left: 4px solid #fd7e14;
        padding: 10px 14px;
        border-radius: 4px;
        margin-bottom: 6px;
        color: #7d3c00;
    }
    .flag-moderate {
        background: #fff3cd;
        border-left: 4px solid #ffc107;
        padding: 10px 14px;
        border-radius: 4px;
        margin-bottom: 6px;
        color: #664d03;
    }
    .flag-low {
        background: #d4edda;
        border-left: 4px solid #28a745;
        padding: 10px 14px;
        border-radius: 4px;
        margin-bottom: 6px;
        color: #155724;
    }
    .who-confirmed {
        background: #d4edda;
        padding: 8px 12px;
        border-radius: 4px;
        margin-bottom: 4px;
        color: #155724;
    }
    .who-flagged {
        background: #fff3cd;
        padding: 8px 12px;
        border-radius: 4px;
        margin-bottom: 4px;
        color: #664d03;
    }
    .who-missing {
        background: #f8d7da;
        padding: 8px 12px;
        border-radius: 4px;
        margin-bottom: 4px;
        color: #721c24;
    }
    .section-divider {
        border-top: 1px solid #dee2e6;
        margin: 1.2rem 0;
    }
</style>
"""

# ── Config ────────────────────────────────────────────────────────────────────

@st.cache_resource
def get_config():
    return load_config()


# ── Helpers ───────────────────────────────────────────────────────────────────

def get_saved_cases() -> list:
    """Returns list of saved case IDs sorted newest first."""
    files = sorted(
        CASES_DIR.glob("*.json"),
        key=os.path.getmtime,
        reverse=True,
    )
    return [f.stem for f in files]


def load_case(case_id: str) -> dict:
    path = CASES_DIR / f"{case_id}.json"
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def load_report(case_id: str) -> dict:
    path = REPORTS_DIR / f"{case_id}_risk_report.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def load_briefing(case_id: str) -> dict:
    path = BRIEFINGS_DIR / f"{case_id}_briefing.json"
    if path.exists():
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    return None


def load_briefing_md(case_id: str) -> str:
    path = BRIEFINGS_DIR / f"{case_id}_briefing.md"
    if path.exists():
        return path.read_text(encoding="utf-8")
    return ""


def reconstruct_case(case_data: dict) -> SurgicalCase:
    """Reconstructs SurgicalCase from saved JSON dict."""
    return SurgicalCase(
        case_id=case_data["case_id"],
        patient=PatientProfile(**case_data["patient"]),
        procedure=ProcedureDetails(**case_data["procedure"]),
        deformity=DeformityParameters(**case_data["deformity"]),
        implant=ImplantPlan(**case_data["implant"]),
        case_style=case_data["case_style"],
        created_at=case_data["created_at"],
    )


def reconstruct_report(report_data: dict) -> RiskReport:
    """Reconstructs RiskReport from saved JSON dict."""

    class SimpleFlag:
        def __init__(self, d):
            self.__dict__.update(d)

    return RiskReport(
        case_id=report_data["case_id"],
        complexity_score=report_data["complexity_score"],
        complexity_level=report_data["complexity_level"],
        risk_flags=[
            SimpleFlag(f)
            for f in report_data.get("risk_flags", [])
        ],
        narrative_summary=report_data.get(
            "narrative_summary", ""
        ),
        anaesthetic_considerations=report_data.get(
            "anaesthetic_considerations", ""
        ),
        plan_modifications=report_data.get(
            "plan_modifications", []
        ),
        missing_information=report_data.get(
            "missing_information", []
        ),
        generated_at=report_data.get("generated_at", ""),
        model_used=report_data.get("model_used", ""),
    )


# ── Complexity Gauge ──────────────────────────────────────────────────────────

def render_complexity_gauge(score: int, level: str) -> None:
    """Renders a Plotly gauge chart for complexity score."""
    level_colours = {
        "low":      "#28a745",
        "moderate": "#ffc107",
        "high":     "#fd7e14",
        "critical": "#dc3545",
    }
    colour = level_colours.get(level, "#6c757d")

    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        domain={"x": [0, 1], "y": [0, 1]},
        title={
            "text": f"Complexity — {level.upper()}",
            "font": {"size": 18},
        },
        gauge={
            "axis": {
                "range": [0, 10],
                "tickwidth": 1,
            },
            "bar": {"color": colour},
            "steps": [
                {"range": [0, 3],  "color": "#d4edda"},
                {"range": [3, 6],  "color": "#fff3cd"},
                {"range": [6, 8],  "color": "#fde8d0"},
                {"range": [8, 10], "color": "#f8d7da"},
            ],
            "threshold": {
                "line": {"color": colour, "width": 4},
                "thickness": 0.75,
                "value": score,
            },
        },
    ))
    fig.update_layout(
        height=280,
        margin=dict(t=60, b=20, l=30, r=30),
    )
    st.plotly_chart(fig, width='stretch')


# ── Sidebar ───────────────────────────────────────────────────────────────────

def render_sidebar() -> str:
    """Renders sidebar and returns selected page."""
    st.sidebar.markdown("## 🦴 SurgiBrief")
    st.sidebar.markdown(
        "**Pre-Operative Intelligence Suite**"
    )
    st.sidebar.markdown("---")

    page = st.sidebar.radio(
        "Navigation",
        options=[
            "➕ New Case",
            "⚠️ Risk Report",
            "📋 OR Briefing",
            "🗂️ Case History",
        ],
        label_visibility="collapsed",
    )

    st.sidebar.markdown("---")

    # Model switcher
    config = get_config()
    st.sidebar.markdown("**Model Provider**")
    provider = st.sidebar.selectbox(
        "Provider",
        options=["ollama", "openai", "anthropic"],
        index=["ollama", "openai", "anthropic"].index(
            config["model"]["provider"]
        ),
        label_visibility="collapsed",
    )
    if provider != config["model"]["provider"]:
        config["model"]["provider"] = provider

    model_name = config["model"][provider].get("model", "")
    st.sidebar.caption(f"Model: {model_name}")

    st.sidebar.markdown("---")

    # Case stats
    cases = get_saved_cases()
    st.sidebar.markdown(f"**Saved Cases:** {len(cases)}")

    if cases:
        reports = [
            c for c in cases
            if (REPORTS_DIR / f"{c}_risk_report.json").exists()
        ]
        st.sidebar.markdown(f"**Risk Reports:** {len(reports)}")
        briefings = [
            c for c in cases
            if (BRIEFINGS_DIR / f"{c}_briefing.json").exists()
        ]
        st.sidebar.markdown(f"**Briefings:** {len(briefings)}")

    st.sidebar.markdown("---")
    st.sidebar.markdown(
        "<small>Built by S Xie<br>"
        "Health AI Portfolio Project</small>",
        unsafe_allow_html=True,
    )

    return page


# ── Page 1: New Case ──────────────────────────────────────────────────────────

def render_new_case():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown(
        '<div class="main-header">🦴 SurgiBrief</div>',
        unsafe_allow_html=True,
    )
    st.markdown(
        '<div class="sub-header">'
        'Pre-Operative Intelligence Suite — '
        'Risk assessment and OR briefing generation'
        '</div>',
        unsafe_allow_html=True,
    )

    config = get_config()

    with st.form("case_input_form"):

        st.markdown("### Patient Profile")
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            age = st.number_input(
                "Age", min_value=18, max_value=100, value=68
            )
        with col2:
            sex = st.selectbox("Sex", ["male", "female"])
        with col3:
            bmi = st.number_input(
                "BMI", min_value=15.0,
                max_value=60.0, value=28.5, step=0.1,
            )
        with col4:
            asa = st.selectbox(
                "ASA Grade", [1, 2, 3, 4], index=1
            )

        col5, col6, col7, col8 = st.columns(4)
        with col5:
            diabetes = st.checkbox("Diabetes")
        with col6:
            diabetes_type = st.selectbox(
                "Diabetes Type",
                ["type_1", "type_2"],
                disabled=not diabetes,
            )
        with col7:
            hypertension = st.checkbox("Hypertension")
        with col8:
            cardiac = st.checkbox("Cardiac History")

        col9, col10, col11, col12 = st.columns(4)
        with col9:
            anticoag = st.checkbox("Anticoagulation")
        with col10:
            anticoag_agent = st.selectbox(
                "Agent",
                ["warfarin", "rivaroxaban", "apixaban",
                 "dabigatran", "clopidogrel"],
                disabled=not anticoag,
            )
        with col11:
            osteoporosis = st.checkbox("Osteoporosis")
        with col12:
            renal = st.checkbox("Renal Impairment")

        col13, col14 = st.columns(2)
        with col13:
            prev_surgery = st.checkbox(
                "Previous Ipsilateral Surgery"
            )
        with col14:
            smoker = st.checkbox("Smoker")

        allergies_input = st.text_input(
            "Known Allergies (comma separated, leave blank if none)",
            placeholder="e.g. penicillin, latex",
        )

        st.markdown(
            '<div class="section-divider"></div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Procedure Details")

        col_p1, col_p2, col_p3 = st.columns(3)
        with col_p1:
            procedure_type = st.selectbox(
                "Procedure",
                [
                    "total_knee_replacement",
                    "total_hip_replacement",
                    "unicompartmental_knee_replacement",
                ],
                format_func=lambda x: x.replace(
                    "_", " "
                ).title(),
            )
        with col_p2:
            laterality = st.selectbox(
                "Laterality",
                ["right", "left", "bilateral"],
            )
        with col_p3:
            surgeon_grade = st.selectbox(
                "Surgeon Grade",
                ["consultant", "registrar", "fellow"],
            )

        col_p4, col_p5, col_p6 = st.columns(3)
        with col_p4:
            approach_options = {
                "total_knee_replacement": [
                    "medial_parapatellar",
                    "subvastus",
                    "midvastus",
                ],
                "total_hip_replacement": [
                    "posterior",
                    "direct_anterior",
                    "anterolateral",
                    "direct_lateral",
                ],
                "unicompartmental_knee_replacement": [
                    "minimally_invasive_medial",
                    "minimally_invasive_lateral",
                ],
            }
            approach = st.selectbox(
                "Approach",
                approach_options[procedure_type],
                format_func=lambda x: x.replace(
                    "_", " "
                ).title(),
            )
        with col_p5:
            anaesthesia = st.selectbox(
                "Anaesthesia",
                ["spinal", "general", "combined_spinal_epidural"],
                format_func=lambda x: x.replace(
                    "_", " "
                ).title(),
            )
        with col_p6:
            hospital = st.selectbox(
                "Hospital Setting",
                ["teaching", "district_general", "private"],
                format_func=lambda x: x.replace(
                    "_", " "
                ).title(),
            )

        col_p7, col_p8, col_p9, col_p10 = st.columns(4)
        with col_p7:
            tourniquet = st.checkbox(
                "Tourniquet Planned",
                value=(
                    procedure_type != "total_hip_replacement"
                ),
            )
        with col_p8:
            navigation = st.checkbox("Navigation Planned")
        with col_p9:
            is_revision = st.checkbox("Revision Surgery")
        with col_p10:
            bilateral_sim = laterality == "bilateral"

        nav_system = None
        revision_reason = None
        if navigation:
            nav_system = st.text_input(
                "Navigation System",
                placeholder="e.g. Stryker Mako",
            )
        if is_revision:
            revision_reason = st.selectbox(
                "Revision Reason",
                [
                    "aseptic loosening",
                    "periprosthetic joint infection",
                    "instability",
                    "periprosthetic fracture",
                ],
            )

        st.markdown(
            '<div class="section-divider"></div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Deformity Parameters")

        col_d1, col_d2, col_d3 = st.columns(3)
        with col_d1:
            vv = st.number_input(
                "Varus (+) / Valgus (-) degrees",
                min_value=-30.0,
                max_value=30.0,
                value=5.0,
                step=0.5,
                help="Positive = varus, Negative = valgus",
            )
        with col_d2:
            ffd = st.number_input(
                "Fixed Flexion Deformity (degrees)",
                min_value=0.0,
                max_value=60.0,
                value=5.0,
                step=0.5,
            )
        with col_d3:
            lld = st.number_input(
                "Leg Length Discrepancy (mm)",
                min_value=0.0,
                max_value=50.0,
                value=0.0,
                step=0.5,
            )

        col_d4, col_d5, col_d6 = st.columns(3)
        with col_d4:
            bone_loss = st.checkbox("Bone Loss Present")
        with col_d5:
            bone_loss_location = st.selectbox(
                "Bone Loss Location",
                [
                    "medial tibial plateau",
                    "lateral tibial plateau",
                    "medial femoral condyle",
                    "acetabulum",
                    "proximal femur",
                ],
                disabled=not bone_loss,
            )
        with col_d6:
            bone_loss_grade = st.selectbox(
                "Bone Loss Grade",
                ["mild", "moderate", "severe"],
                disabled=not bone_loss,
            )

        st.markdown(
            '<div class="section-divider"></div>',
            unsafe_allow_html=True,
        )
        st.markdown("### Implant Plan")

        col_i1, col_i2, col_i3 = st.columns(3)
        with col_i1:
            manufacturer = st.selectbox(
                "Manufacturer",
                ["Stryker", "Zimmer Biomet", "Smith+Nephew"],
            )
        with col_i2:
            system = st.text_input(
                "Implant System",
                value=IMPLANT_SYSTEMS[manufacturer][
                    procedure_type
                ],
            )
        with col_i3:
            fixation = st.selectbox(
                "Fixation",
                ["cemented", "cementless", "hybrid"],
            )

        col_i4, col_i5, col_i6 = st.columns(3)
        with col_i4:
            alignment = st.selectbox(
                "Alignment Technique",
                [
                    "mechanical_alignment",
                    "kinematic_alignment",
                    "restricted_kinematic_alignment",
                    "N/A",
                ],
                format_func=lambda x: x.replace(
                    "_", " "
                ).title(),
            )
        with col_i5:
            patella = st.selectbox(
                "Patella Resurfacing",
                ["Yes", "No", "Not applicable"],
            )
        with col_i6:
            trial_available = st.checkbox(
                "Trial Sizes Available", value=True
            )

        st.markdown("---")

        # Case ID
        case_id = st.text_input(
            "Case ID",
            value=f"CASE-{datetime.now().strftime('%Y%m%d-%H%M')}",
        )

        submitted = st.form_submit_button(
            "🚀 Generate Risk Assessment and Briefing",
            type="primary",
            width='stretch',
        )

    if submitted:
        # Parse allergies
        allergies = (
            [a.strip() for a in allergies_input.split(",")
             if a.strip()]
            if allergies_input else []
        )

        # Build case
        case = SurgicalCase(
            case_id=case_id,
            patient=PatientProfile(
                age=age,
                sex=sex,
                bmi=bmi,
                asa_grade=asa,
                diabetes=diabetes,
                diabetes_type=(
                    diabetes_type if diabetes else None
                ),
                hypertension=hypertension,
                anticoagulation=anticoag,
                anticoagulation_agent=(
                    anticoag_agent if anticoag else None
                ),
                osteoporosis=osteoporosis,
                previous_ipsilateral_surgery=prev_surgery,
                previous_surgery_detail=None,
                smoker=smoker,
                renal_impairment=renal,
                cardiac_history=cardiac,
                known_allergies=allergies,
            ),
            procedure=ProcedureDetails(
                procedure_type=procedure_type,
                laterality=laterality,
                approach=approach,
                surgeon_grade=surgeon_grade,
                hospital_setting=hospital,
                anaesthesia_planned=anaesthesia,
                tourniquet_planned=tourniquet,
                navigation_planned=navigation,
                navigation_system=(
                    nav_system if navigation else None
                ),
                is_revision=is_revision,
                revision_reason=(
                    revision_reason if is_revision else None
                ),
            ),
            deformity=DeformityParameters(
                varus_valgus_degrees=vv,
                fixed_flexion_deformity=ffd,
                leg_length_discrepancy_mm=lld,
                bone_loss_present=bone_loss,
                bone_loss_location=(
                    bone_loss_location if bone_loss else None
                ),
                bone_loss_grade=(
                    bone_loss_grade if bone_loss else None
                ),
            ),
            implant=ImplantPlan(
                manufacturer=manufacturer,
                system=system,
                fixation_method=fixation,
                bearing_type=None,
                patella_resurfacing_planned=(
                    True if patella == "Yes"
                    else False if patella == "No"
                    else None
                ),
                alignment_technique=(
                    alignment if alignment != "N/A" else None
                ),
                custom_implant=False,
                trial_sizes_available=trial_available,
            ),
            case_style="custom",
            created_at=datetime.now().isoformat(),
        )

        # Save case
        CASES_DIR.mkdir(parents=True, exist_ok=True)
        case_file = CASES_DIR / f"{case_id}.json"
        import dataclasses
        with open(case_file, "w", encoding="utf-8") as f:
            json.dump(dataclasses.asdict(case), f, indent=2)

        # Run pipeline
        st.markdown("---")
        st.markdown("### Processing")

        col_s1, col_s2, col_s3 = st.columns(3)
        with col_s1:
            s1 = st.empty()
            s1.markdown("⏳ Scoring risk factors...")
        with col_s2:
            s2 = st.empty()
            s2.markdown("⬜ Analysing with AI...")
        with col_s3:
            s3 = st.empty()
            s3.markdown("⬜ Generating briefing...")

        try:
            # Step 1 — Rule-based scoring
            scoring_result = score_case(case)
            s1.markdown(
                f"✅ Risk scored: "
                f"{scoring_result['complexity_score']}/10 "
                f"— {scoring_result['complexity_level'].upper()}"
            )

            # Step 2 — LLM analysis
            s2.markdown("⏳ Analysing with AI...")
            report, analysis = analyse_case(
                case, scoring_result, config
            )
            save_risk_report(
                report, analysis, REPORTS_DIR
            )
            s2.markdown(
                f"✅ AI analysis complete — "
                f"{len(report.risk_flags)} flags identified"
            )

            # Step 3 — Briefing
            s3.markdown("⏳ Generating OR briefing...")
            briefing, briefing_data = generate_briefing(
                case, report, config
            )
            save_briefing_json(
                briefing, briefing_data, BRIEFINGS_DIR
            )
            save_briefing_markdown(
                briefing, briefing_data, report, BRIEFINGS_DIR
            )
            s3.markdown("✅ OR briefing generated")

            # Store in session state
            st.session_state["current_case_id"] = case_id
            st.session_state["current_case"] = case
            st.session_state["current_report"] = report
            st.session_state["current_analysis"] = analysis
            st.session_state["current_briefing"] = briefing
            st.session_state["current_briefing_data"] = briefing_data

            st.success(
                f"Case {case_id} complete. "
                f"Navigate to **Risk Report** or **OR Briefing** "
                f"to explore results."
            )

            # Quick preview
            st.markdown("---")
            st.markdown("### Quick Preview")

            level_colours = {
                "low": "#28a745",
                "moderate": "#fd7e14",
                "high": "#dc3545",
                "critical": "#8b0000",
            }
            colour = level_colours.get(
                report.complexity_level, "#666"
            )

            col_r1, col_r2, col_r3, col_r4 = st.columns(4)
            with col_r1:
                st.metric(
                    "Complexity Score",
                    f"{report.complexity_score}/10",
                )
            with col_r2:
                st.metric(
                    "Complexity Level",
                    report.complexity_level.upper(),
                )
            with col_r3:
                st.metric(
                    "Risk Flags",
                    len(report.risk_flags),
                )
            with col_r4:
                who_flagged = sum(
                    1 for i in briefing.who_checklist
                    if i.status == "flagged"
                )
                st.metric(
                    "WHO Items Flagged",
                    who_flagged,
                )

            st.markdown(
                f'<div class="risk-card">'
                f'<strong>Risk Summary</strong><br><br>'
                f'{report.narrative_summary}'
                f'</div>',
                unsafe_allow_html=True,
            )

        except Exception as e:
            st.error(f"Pipeline error: {str(e)}")
            raise e


# ── Page 2: Risk Report ───────────────────────────────────────────────────────

def render_risk_report():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("## ⚠️ Risk Report")

    # Load from session or file
    case_id = st.session_state.get("current_case_id")
    saved_cases = get_saved_cases()

    if not saved_cases:
        st.warning(
            "No cases found. Create a case on the **New Case** page."
        )
        return

    selected_id = st.selectbox(
        "Select Case",
        saved_cases,
        index=(
            saved_cases.index(case_id)
            if case_id in saved_cases else 0
        ),
        label_visibility="collapsed",
    )

    report_data = load_report(selected_id)
    if not report_data:
        st.warning(
            f"No risk report found for {selected_id}. "
            "Run the pipeline first."
        )
        return

    report = reconstruct_report(report_data)
    analysis = report_data.get("extended_analysis", {})

    st.markdown("---")

    # ── Score and Gauge ──
    col_g, col_m = st.columns([1, 2])

    with col_g:
        render_complexity_gauge(
            report.complexity_score,
            report.complexity_level,
        )

    with col_m:
        st.markdown("### Clinical Narrative")
        st.markdown(
            f'<div class="risk-card">'
            f'{report.narrative_summary}'
            f'</div>',
            unsafe_allow_html=True,
        )

        if report.anaesthetic_considerations:
            st.markdown("**Anaesthetic Considerations**")
            st.info(report.anaesthetic_considerations)

    st.markdown("---")

    # ── Risk Flags ──
    st.markdown("### Risk Flags")

    if not report.risk_flags:
        st.success("No risk flags identified.")
    else:
        severity_order = ["critical", "high", "moderate", "low"]
        sorted_flags = sorted(
            report.risk_flags,
            key=lambda f: severity_order.index(f.severity)
            if f.severity in severity_order else 99,
        )

        for flag in sorted_flags:
            css_class = f"flag-{flag.severity}"
            severity_icon = {
                "critical": "🔴",
                "high": "🟠",
                "moderate": "🟡",
                "low": "🟢",
            }.get(flag.severity, "⚪")

            st.markdown(
                f'<div class="{css_class}">'
                f'<strong>{severity_icon} [{flag.severity.upper()}] '
                f'{flag.factor}</strong>'
                f'<br><small>+{flag.score_contribution} complexity points'
                f'</small><br><br>'
                f'<em>Recommendation:</em> {flag.recommendation}'
                f'<br><small><em>Evidence: {flag.evidence_basis}'
                f'</em></small>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("---")

    # ── Plan Modifications ──
    mods = analysis.get("plan_modifications", [])
    if mods:
        st.markdown("### Plan Modifications Suggested")
        for mod in mods:
            st.markdown(f"→ {mod}")

    # ── Pre-op Actions ──
    actions = analysis.get("pre_op_actions_required", [])
    if actions:
        st.markdown("### Pre-Op Actions Required")
        for action in actions:
            st.warning(f"⚠️ {action}")

    # ── Intraoperative Alerts ──
    alerts = analysis.get("intraoperative_alerts", [])
    if alerts:
        st.markdown("### Intraoperative Alerts")
        for alert in alerts:
            st.error(f"🔴 {alert}")

    # ── Missing Information ──
    if report.missing_information:
        st.markdown("### Missing Information")
        for item in report.missing_information:
            st.markdown(f"❓ {item}")

    # ── Risk Flag Chart ──
    st.markdown("---")
    st.markdown("### Risk Flag Distribution")

    if report.risk_flags:
        from collections import Counter
        severity_counts = Counter(
            f.severity for f in report.risk_flags
        )
        category_counts = Counter(
            f.category for f in report.risk_flags
        )

        col_c1, col_c2 = st.columns(2)

        with col_c1:
            fig_sev = px.bar(
                x=list(severity_counts.keys()),
                y=list(severity_counts.values()),
                title="Flags by Severity",
                color=list(severity_counts.keys()),
                color_discrete_map={
                    "critical": "#dc3545",
                    "high": "#fd7e14",
                    "moderate": "#ffc107",
                    "low": "#28a745",
                },
            )
            fig_sev.update_layout(
                height=280,
                showlegend=False,
                margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig_sev, width='stretch')

        with col_c2:
            fig_cat = px.pie(
                values=list(category_counts.values()),
                names=list(category_counts.keys()),
                title="Flags by Category",
                hole=0.4,
                color_discrete_sequence=[
                    "#1f4e79", "#2e75b6",
                    "#9dc3e6", "#c5d9f1",
                ],
            )
            fig_cat.update_layout(
                height=280,
                margin=dict(t=40, b=0),
            )
            st.plotly_chart(fig_cat, width='stretch')


# ── Page 3: OR Briefing ───────────────────────────────────────────────────────

def render_or_briefing():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("## 📋 OR Briefing")

    saved_cases = get_saved_cases()
    if not saved_cases:
        st.warning(
            "No cases found. Create a case on the **New Case** page."
        )
        return

    case_id = st.session_state.get("current_case_id")
    selected_id = st.selectbox(
        "Select Case",
        saved_cases,
        index=(
            saved_cases.index(case_id)
            if case_id in saved_cases else 0
        ),
        label_visibility="collapsed",
    )

    briefing_data = load_briefing(selected_id)
    report_data = load_report(selected_id)

    if not briefing_data or not report_data:
        st.warning(
            f"No briefing found for {selected_id}. "
            "Run the pipeline first."
        )
        return

    report = reconstruct_report(report_data)
    extended = briefing_data.get("extended_briefing", {})

    st.markdown("---")

    # ── Header metrics ──
    level_emoji = {
        "low": "🟢", "moderate": "🟡",
        "high": "🟠", "critical": "🔴",
    }
    emoji = level_emoji.get(
        briefing_data.get("complexity_level", ""), "⚪"
    )

    col_h1, col_h2, col_h3, col_h4 = st.columns(4)
    with col_h1:
        st.metric(
            "Complexity",
            f"{emoji} {briefing_data.get('complexity_level', '').upper()}",
        )
    with col_h2:
        who_items = briefing_data.get("who_checklist", [])
        flagged = sum(
            1 for i in who_items if i.get("status") == "flagged"
        )
        st.metric("WHO Items Flagged", flagged)
    with col_h3:
        challenges = briefing_data.get(
            "anticipated_challenges", []
        )
        st.metric("Anticipated Challenges", len(challenges))
    with col_h4:
        missing = briefing_data.get("missing_information", [])
        st.metric("Missing Information", len(missing))

    st.markdown("---")

    # ── Tabs ──
    tab1, tab2, tab3, tab4 = st.tabs([
        "📄 Briefing",
        "✋ WHO Checklist",
        "⚙️ Team & Equipment",
        "📥 Download",
    ])

    # Tab 1 — Briefing
    with tab1:
        st.markdown("### Patient Summary")
        st.markdown(
            f'<div class="risk-card">'
            f'{briefing_data.get("patient_summary", "")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        st.markdown("### Procedure")
        st.markdown(
            f'<div class="risk-card">'
            f'{briefing_data.get("procedure_summary", "")}'
            f'<br><br>'
            f'<strong>Implant:</strong> '
            f'{briefing_data.get("implant_summary", "")}'
            f'</div>',
            unsafe_allow_html=True,
        )

        # Anticipated challenges
        if challenges:
            st.markdown("### Anticipated Challenges")
            for challenge in challenges:
                st.markdown(
                    f'<div class="flag-high">'
                    f'⚠️ {challenge}'
                    f'</div>',
                    unsafe_allow_html=True,
                )

        # Anaesthetic points
        anaesthetic_points = extended.get(
            "anaesthetic_briefing_points", []
        )
        if anaesthetic_points:
            st.markdown("### Anaesthetic Briefing Points")
            for point in anaesthetic_points:
                st.markdown(f"- {point}")

        # Post-op plan
        post_op = extended.get("post_op_plan", [])
        if post_op:
            st.markdown("### Post-Operative Plan")
            for item in post_op:
                st.markdown(f"- {item}")

        # Missing information
        if missing:
            st.markdown("### Missing Information")
            for item in missing:
                st.warning(f"❓ {item}")

    # Tab 2 — WHO Checklist
    with tab2:
        st.markdown("### WHO Surgical Safety Checklist")

        phases = [
            ("sign_in", "✋ Sign In — Before Anaesthesia"),
            ("time_out", "⏸️ Time Out — Before Incision"),
            ("sign_out", "✅ Sign Out — Before Patient Leaves OR"),
        ]

        for phase_key, phase_title in phases:
            phase_items = [
                i for i in who_items
                if i.get("phase") == phase_key
            ]
            if phase_items:
                st.markdown(f"#### {phase_title}")
                for item in phase_items:
                    status = item.get("status", "confirmed")
                    css_class = f"who-{status}"
                    icon = {
                        "confirmed": "☑",
                        "flagged": "⚠️",
                        "missing": "❌",
                    }.get(status, "☐")

                    note = item.get("note", "")
                    note_html = (
                        f"<br><small><em>{note}</em></small>"
                        if note else ""
                    )

                    st.markdown(
                        f'<div class="{css_class}">'
                        f'{icon} {item.get("item", "")}'
                        f'{note_html}'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                st.markdown("")

        # WHO summary chart
        st.markdown("### Checklist Summary")
        confirmed = sum(
            1 for i in who_items
            if i.get("status") == "confirmed"
        )
        flagged_count = sum(
            1 for i in who_items
            if i.get("status") == "flagged"
        )
        missing_count = sum(
            1 for i in who_items
            if i.get("status") == "missing"
        )

        fig_who = go.Figure(go.Bar(
            x=["Confirmed", "Flagged", "Missing"],
            y=[confirmed, flagged_count, missing_count],
            marker_color=["#28a745", "#ffc107", "#dc3545"],
            text=[confirmed, flagged_count, missing_count],
            textposition="outside",
        ))
        fig_who.update_layout(
            height=250,
            margin=dict(t=20, b=20),
            showlegend=False,
        )
        st.plotly_chart(fig_who, width='stretch')

    # Tab 3 — Team and Equipment
    with tab3:
        col_t1, col_t2 = st.columns(2)

        with col_t1:
            st.markdown("### Team Requirements")
            team_reqs = briefing_data.get(
                "team_requirements", []
            )
            for req in team_reqs:
                st.markdown(f"- 👤 {req}")

            st.markdown("### Pre-Op Checklist")
            pre_op = extended.get("pre_op_checklist_items", [])
            for item in pre_op:
                st.checkbox(item, key=f"preop_{item[:20]}")

        with col_t2:
            st.markdown("### Equipment and Implants")
            equip_reqs = briefing_data.get(
                "equipment_requirements", []
            )
            for eq in equip_reqs:
                st.markdown(f"- 🔧 {eq}")

    # Tab 4 — Download
    with tab4:
        st.markdown("### Download Briefing Document")
        st.markdown(
            "Download the complete OR briefing as a "
            "markdown document for printing or sharing."
        )

        md_content = load_briefing_md(selected_id)
        if md_content:
            st.download_button(
                label="📄 Download OR Briefing (Markdown)",
                data=md_content,
                file_name=f"{selected_id}_briefing.md",
                mime="text/markdown",
                width='stretch',
            )

            json_content = json.dumps(briefing_data, indent=2)
            st.download_button(
                label="🗂️ Download Briefing (JSON)",
                data=json_content,
                file_name=f"{selected_id}_briefing.json",
                mime="application/json",
                width='stretch',
            )

            st.markdown("---")
            st.markdown("### Briefing Preview")
            st.text_area(
                label="Briefing markdown content",
                value=md_content,
                height=400,
                label_visibility="collapsed",
            )
        else:
            st.warning("Briefing markdown file not found.")


# ── Page 4: Case History ──────────────────────────────────────────────────────

def render_case_history():
    st.markdown(CUSTOM_CSS, unsafe_allow_html=True)
    st.markdown("## 🗂️ Case History")

    saved_cases = get_saved_cases()
    if not saved_cases:
        st.warning(
            "No cases found. Create a case on the **New Case** page."
        )
        return

    # Build summary table
    rows = []
    for case_id in saved_cases:
        case_data = load_case(case_id)
        report_data = load_report(case_id)

        row = {
            "Case ID": case_id,
            "Procedure": case_data["procedure"][
                "procedure_type"
            ].replace("_", " ").title(),
            "Laterality": case_data["procedure"]["laterality"],
            "Age": case_data["patient"]["age"],
            "BMI": case_data["patient"]["bmi"],
            "ASA": case_data["patient"]["asa_grade"],
            "Style": case_data.get("case_style", "custom"),
            "Complexity": (
                f"{report_data['complexity_score']}/10 — "
                f"{report_data['complexity_level'].upper()}"
                if report_data else "Not scored"
            ),
            "Flags": (
                len(report_data.get("risk_flags", []))
                if report_data else "-"
            ),
            "Briefing": (
                "✅" if (
                    BRIEFINGS_DIR / f"{case_id}_briefing.json"
                ).exists() else "❌"
            ),
        }
        rows.append(row)

    df = pd.DataFrame(rows)

    # Filters
    col_f1, col_f2 = st.columns(2)
    with col_f1:
        filter_proc = st.selectbox(
            "Filter by Procedure",
            ["All"] + sorted(df["Procedure"].unique().tolist()),
        )
    with col_f2:
        filter_style = st.selectbox(
            "Filter by Style",
            ["All"] + sorted(df["Style"].unique().tolist()),
        )

    filtered_df = df.copy()
    if filter_proc != "All":
        filtered_df = filtered_df[
            filtered_df["Procedure"] == filter_proc
        ]
    if filter_style != "All":
        filtered_df = filtered_df[
            filtered_df["Style"] == filter_style
        ]

    st.markdown(
        f"**{len(filtered_df)} cases** in history"
    )
    st.dataframe(
        filtered_df,
        width='stretch',
        height=350,
    )

    st.markdown("---")

    # Summary charts
    if len(df) > 0:
        col_c1, col_c2, col_c3 = st.columns(3)

        with col_c1:
            proc_counts = df["Procedure"].value_counts()
            fig_proc = px.pie(
                values=proc_counts.values,
                names=proc_counts.index,
                title="By Procedure",
                hole=0.4,
                color_discrete_sequence=[
                    "#1f4e79", "#2e75b6", "#9dc3e6"
                ],
            )
            fig_proc.update_layout(
                height=250,
                margin=dict(t=40, b=0),
            )
            st.plotly_chart(fig_proc, width='stretch')

        with col_c2:
            style_counts = df["Style"].value_counts()
            style_colours = {
                "routine": "#28a745",
                "complex": "#fd7e14",
                "high_risk": "#dc3545",
                "custom": "#6c757d",
            }
            fig_style = px.bar(
                x=style_counts.index,
                y=style_counts.values,
                title="By Case Style",
                color=style_counts.index,
                color_discrete_map=style_colours,
            )
            fig_style.update_layout(
                height=250,
                showlegend=False,
                margin=dict(t=40, b=20),
            )
            st.plotly_chart(fig_style, width='stretch')

        with col_c3:
            scored = df[df["Complexity"] != "Not scored"]
            if len(scored) > 0:
                scores = scored["Complexity"].apply(
                    lambda x: int(x.split("/")[0])
                    if "/" in str(x) else 0
                )
                fig_score = px.histogram(
                    x=scores,
                    nbins=10,
                    range_x=[0, 10],
                    title="Complexity Score Distribution",
                    color_discrete_sequence=["#1f4e79"],
                )
                fig_score.update_layout(
                    height=250,
                    margin=dict(t=40, b=20),
                )
                st.plotly_chart(
                    fig_score, width='stretch'
                )

    # Load case into session
    st.markdown("---")
    st.markdown("### Load Case")
    load_id = st.selectbox(
        "Select case to load",
        saved_cases,
        label_visibility="collapsed",
    )
    if st.button(
        "Load Selected Case",
        width='stretch',
    ):
        st.session_state["current_case_id"] = load_id
        st.success(
            f"Case {load_id} loaded. "
            "Navigate to **Risk Report** or **OR Briefing**."
        )


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    page = render_sidebar()

    if page == "➕ New Case":
        render_new_case()
    elif page == "⚠️ Risk Report":
        render_risk_report()
    elif page == "📋 OR Briefing":
        render_or_briefing()
    elif page == "🗂️ Case History":
        render_case_history()


if __name__ == "__main__":
    main()