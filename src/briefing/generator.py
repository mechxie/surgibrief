"""
SurgiBrief
src/briefing/generator.py

OR Briefing Generator.

Takes a surgical case and risk report and produces:
  - Complete WHO Surgical Safety Checklist
  - LLM-generated briefing narrative
  - Structured ORBriefing JSON
  - Downloadable markdown briefing document

Author: S Xie
"""

import json
import re
import yaml
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from rich.console import Console
from src.core.model_client import get_client, load_config
from src.core.schemas import (
    SurgicalCase,
    RiskReport,
    ORBriefing,
    WHOChecklistItem,
)
from src.briefing.who_checklist import build_who_checklist

console = Console()


# ── Prompt Loader ─────────────────────────────────────────────────────────────

def load_prompt(
    path: str = "prompts/briefing_prompt.txt",
) -> str:
    with open(path, encoding="utf-8") as f:
        return f.read()


# ── JSON Parser ───────────────────────────────────────────────────────────────

def parse_json_response(raw: str) -> dict:
    """Robustly parses JSON from LLM response."""
    try:
        return json.loads(raw.strip())
    except json.JSONDecodeError:
        pass

    matches = re.findall(
        r"```(?:json)?\s*([\s\S]*?)\s*```", raw
    )
    for match in matches:
        try:
            return json.loads(match.strip())
        except json.JSONDecodeError:
            continue

    matches = re.findall(r"\{[\s\S]*\}", raw)
    for match in matches:
        try:
            return json.loads(match)
        except json.JSONDecodeError:
            continue

    raise ValueError("Could not parse JSON from LLM response")


# ── Context Builder ───────────────────────────────────────────────────────────

def build_briefing_context(
    case: SurgicalCase,
    report: RiskReport,
) -> str:
    """
    Builds the LLM context for briefing generation.
    Combines case data and risk report into a clear summary.
    """
    p = case.patient
    proc = case.procedure
    implant = case.implant
    deformity = case.deformity

    # Format risk flags
    high_flags = [
        f for f in report.risk_flags
        if f.severity in ("high", "critical")
    ]
    all_flags = report.risk_flags

    flag_lines = "\n".join(
        f"  [{f.severity.upper()}] {f.factor}"
        for f in all_flags
    ) if all_flags else "  None"

    return f"""SURGICAL CASE FOR OR BRIEFING
==============================

CASE: {case.case_id}
COMPLEXITY: {report.complexity_score}/10 — {report.complexity_level.upper()}

PATIENT:
  Age: {p.age} | Sex: {p.sex} | BMI: {p.bmi} | ASA: {p.asa_grade}
  Diabetes: {p.diabetes} | Hypertension: {p.hypertension}
  Anticoagulation: {p.anticoagulation} ({p.anticoagulation_agent or 'N/A'})
  Allergies: {', '.join(p.known_allergies) if p.known_allergies else 'None'}
  Previous ipsilateral surgery: {p.previous_ipsilateral_surgery}
  Cardiac history: {p.cardiac_history}
  Renal impairment: {p.renal_impairment}

PROCEDURE:
  Type: {proc.procedure_type.replace('_', ' ').title()}
  Side: {proc.laterality}
  Approach: {proc.approach.replace('_', ' ')}
  Surgeon grade: {proc.surgeon_grade}
  Anaesthesia: {proc.anaesthesia_planned.replace('_', ' ')}
  Tourniquet: {proc.tourniquet_planned}
  Navigation: {proc.navigation_planned} ({proc.navigation_system or 'N/A'})
  Revision: {proc.is_revision} ({proc.revision_reason or 'N/A'})
  Hospital: {proc.hospital_setting}

DEFORMITY:
  Varus/Valgus: {deformity.varus_valgus_degrees} degrees
  Fixed flexion: {deformity.fixed_flexion_deformity} degrees
  Leg length discrepancy: {deformity.leg_length_discrepancy_mm} mm
  Bone loss: {deformity.bone_loss_present} ({deformity.bone_loss_grade or 'N/A'})

IMPLANT PLAN:
  {implant.manufacturer} {implant.system}
  Fixation: {implant.fixation_method}
  Bearing: {implant.bearing_type or 'N/A'}
  Patella resurfacing: {implant.patella_resurfacing_planned}
  Alignment: {implant.alignment_technique or 'N/A'}

RISK FLAGS:
{flag_lines}

NARRATIVE RISK SUMMARY:
{report.narrative_summary}

MISSING INFORMATION:
{chr(10).join(f'  - {m}' for m in report.missing_information) if report.missing_information else '  None'}

Generate a complete OR team briefing from this information.
Return ONLY valid JSON."""


# ── Fallback Briefing ─────────────────────────────────────────────────────────

def _fallback_briefing(
    case: SurgicalCase,
    report: RiskReport,
) -> dict:
    """
    Generates a minimal fallback briefing if LLM fails.
    """
    p = case.patient
    proc = case.procedure
    implant = case.implant

    high_flags = [
        f for f in report.risk_flags
        if f.severity in ("high", "critical")
    ]

    return {
        "patient_summary": (
            f"{p.age}-year-old {p.sex}, BMI {p.bmi}, "
            f"ASA grade {p.asa_grade}. "
            f"{'Diabetic. ' if p.diabetes else ''}"
            f"{'On anticoagulation. ' if p.anticoagulation else ''}"
            f"Planned for "
            f"{proc.procedure_type.replace('_', ' ').title()} "
            f"({proc.laterality})."
        ),
        "procedure_summary": (
            f"{proc.procedure_type.replace('_', ' ').title()} "
            f"via {proc.approach.replace('_', ' ')} approach. "
            f"{implant.manufacturer} {implant.system}, "
            f"{implant.fixation_method} fixation. "
            f"{'Navigation planned. ' if proc.navigation_planned else ''}"
            f"{'Revision case. ' if proc.is_revision else ''}"
        ),
        "team_requirements": [
            f"{proc.surgeon_grade.title()} surgeon",
            "Scrub nurse familiar with "
            f"{implant.manufacturer} {implant.system}",
            "Anaesthetist — "
            f"{proc.anaesthesia_planned.replace('_', ' ')}",
        ],
        "equipment_requirements": [
            f"{implant.manufacturer} {implant.system} "
            f"implant set — {implant.fixation_method}",
            f"Trial implant set",
            f"{'Navigation system: ' + proc.navigation_system if proc.navigation_planned and proc.navigation_system else 'Standard instrumentation'}",
        ],
        "anticipated_challenges": [
            f.factor for f in high_flags
        ],
        "pre_op_checklist_items": (
            report.missing_information
            or ["Standard pre-operative checks complete"]
        ),
        "anaesthetic_briefing_points": [
            f"ASA {p.asa_grade} patient — "
            f"{proc.anaesthesia_planned.replace('_', ' ')} planned",
            f"{'Anticoagulation: ' + (p.anticoagulation_agent or 'agent unspecified') if p.anticoagulation else 'No anticoagulation'}",
        ],
        "post_op_plan": [
            "Standard post-operative arthroplasty protocol",
            "VTE prophylaxis as per local guidelines",
            "Physiotherapy day 1 post-operatively",
        ],
    }


# ── Core Generator ────────────────────────────────────────────────────────────

def generate_briefing(
    case: SurgicalCase,
    report: RiskReport,
    config: dict,
) -> ORBriefing:
    """
    Generates the complete OR briefing.

    Combines:
    1. WHO checklist (rule-based)
    2. LLM briefing narrative

    Args:
        case:   SurgicalCase dataclass
        report: RiskReport from Step 2
        config: Config dict

    Returns:
        ORBriefing dataclass
    """
    console.print(
        f"[dim]Generating briefing for {case.case_id}...[/dim]"
    )

    # Build WHO checklist (deterministic)
    who_items = build_who_checklist(case, report)

    # Build LLM briefing
    system_prompt = load_prompt()
    context = build_briefing_context(case, report)

    client = get_client(config)

    try:
        raw_response = client.complete(system_prompt, context)
        briefing_data = parse_json_response(raw_response)
    except Exception as e:
        console.print(
            f"[yellow]LLM briefing failed for "
            f"{case.case_id}: {e}. Using fallback.[/yellow]"
        )
        briefing_data = _fallback_briefing(case, report)

    # Build ORBriefing
    briefing = ORBriefing(
        case_id=case.case_id,
        patient_summary=briefing_data.get(
            "patient_summary", ""
        ),
        procedure_summary=briefing_data.get(
            "procedure_summary", ""
        ),
        implant_summary=(
            f"{case.implant.manufacturer} {case.implant.system} "
            f"— {case.implant.fixation_method} fixation"
        ),
        team_requirements=briefing_data.get(
            "team_requirements", []
        ),
        equipment_requirements=briefing_data.get(
            "equipment_requirements", []
        ),
        anticipated_challenges=briefing_data.get(
            "anticipated_challenges", []
        ),
        who_checklist=who_items,
        missing_information=report.missing_information,
        briefing_narrative=briefing_data.get(
            "procedure_summary", ""
        ),
        complexity_level=report.complexity_level,
        generated_at=datetime.now().isoformat(),
        model_used=client.provider_name(),
    )

    return briefing, briefing_data


# ── Save Outputs ──────────────────────────────────────────────────────────────

def save_briefing_json(
    briefing: ORBriefing,
    briefing_data: dict,
    output_dir: Path,
) -> Path:
    """Saves briefing as structured JSON."""
    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / f"{briefing.case_id}_briefing.json"

    output = {
        **asdict(briefing),
        "extended_briefing": briefing_data,
    }

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return file_path


def save_briefing_markdown(
    briefing: ORBriefing,
    briefing_data: dict,
    report: RiskReport,
    output_dir: Path,
) -> Path:
    """
    Saves briefing as a clean markdown document.
    This is the document the surgical team reads.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / f"{briefing.case_id}_briefing.md"

    level_emoji = {
        "low": "🟢",
        "moderate": "🟡",
        "high": "🟠",
        "critical": "🔴",
    }
    emoji = level_emoji.get(briefing.complexity_level, "⚪")

    lines = []

    # Header
    lines.append(
        f"# OR Briefing — {briefing.case_id}"
    )
    lines.append("")
    lines.append(
        f"**Generated:** {briefing.generated_at[:16].replace('T', ' ')}"
    )
    lines.append(
        f"**Complexity:** {emoji} "
        f"{report.complexity_score}/10 — "
        f"{briefing.complexity_level.upper()}"
    )
    lines.append(
        f"**Model:** {briefing.model_used}"
    )
    lines.append("")
    lines.append("---")
    lines.append("")

    # Patient summary
    lines.append("## Patient Summary")
    lines.append("")
    lines.append(briefing.patient_summary)
    lines.append("")

    # Procedure summary
    lines.append("## Procedure")
    lines.append("")
    lines.append(briefing.procedure_summary)
    lines.append("")
    lines.append(f"**Implant:** {briefing.implant_summary}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Risk summary
    lines.append(
        f"## {emoji} Risk Assessment — "
        f"{report.complexity_score}/10 "
        f"{briefing.complexity_level.upper()}"
    )
    lines.append("")
    lines.append(report.narrative_summary)
    lines.append("")

    if report.risk_flags:
        lines.append("### Risk Flags")
        lines.append("")
        severity_order = ["critical", "high", "moderate", "low"]
        sorted_flags = sorted(
            report.risk_flags,
            key=lambda f: severity_order.index(f.severity)
            if f.severity in severity_order else 99,
        )
        for flag in sorted_flags:
            flag_emoji = {
                "critical": "🔴",
                "high": "🟠",
                "moderate": "🟡",
                "low": "🟢",
            }.get(flag.severity, "⚪")
            lines.append(
                f"- {flag_emoji} **{flag.factor}**  "
            )
            lines.append(
                f"  *{flag.recommendation}*"
            )
        lines.append("")

    lines.append("---")
    lines.append("")

    # Team requirements
    lines.append("## Team Requirements")
    lines.append("")
    for req in briefing.team_requirements:
        lines.append(f"- {req}")
    lines.append("")

    # Equipment requirements
    lines.append("## Equipment and Implants")
    lines.append("")
    for eq in briefing.equipment_requirements:
        lines.append(f"- {eq}")
    lines.append("")
    lines.append("---")
    lines.append("")

    # Anticipated challenges
    if briefing.anticipated_challenges:
        lines.append("## Anticipated Challenges")
        lines.append("")
        for challenge in briefing.anticipated_challenges:
            lines.append(f"- ⚠️ {challenge}")
        lines.append("")

    # Anaesthetic briefing
    anaesthetic_points = briefing_data.get(
        "anaesthetic_briefing_points", []
    )
    if anaesthetic_points:
        lines.append("## Anaesthetic Briefing Points")
        lines.append("")
        for point in anaesthetic_points:
            lines.append(f"- {point}")
        lines.append("")

    lines.append("---")
    lines.append("")

    # WHO Checklist
    lines.append("## WHO Surgical Safety Checklist")
    lines.append("")

    phases = [
        ("sign_in", "✋ Sign In — Before Anaesthesia"),
        ("time_out", "⏸️ Time Out — Before Incision"),
        ("sign_out", "✅ Sign Out — Before Patient Leaves OR"),
    ]

    for phase_key, phase_title in phases:
        phase_items = [
            item for item in briefing.who_checklist
            if item.phase == phase_key
        ]
        if phase_items:
            lines.append(f"### {phase_title}")
            lines.append("")
            for item in phase_items:
                status_icon = {
                    "confirmed": "☑",
                    "flagged": "⚠️",
                    "missing": "❌",
                }.get(item.status, "☐")
                lines.append(
                    f"{status_icon} {item.item}"
                )
                if item.note:
                    lines.append(
                        f"   *{item.note}*"
                    )
            lines.append("")

    lines.append("---")
    lines.append("")

    # Pre-op checklist
    pre_op = briefing_data.get("pre_op_checklist_items", [])
    if pre_op:
        lines.append("## Pre-Op Actions Required")
        lines.append("")
        for action in pre_op:
            lines.append(f"- [ ] {action}")
        lines.append("")

    # Missing information
    if briefing.missing_information:
        lines.append("## Missing Information")
        lines.append("")
        for item in briefing.missing_information:
            lines.append(f"- ❓ {item}")
        lines.append("")

    # Post-op plan
    post_op = briefing_data.get("post_op_plan", [])
    if post_op:
        lines.append("## Post-Operative Plan")
        lines.append("")
        for item in post_op:
            lines.append(f"- {item}")
        lines.append("")

    lines.append("---")
    lines.append("")
    lines.append(
        "*Generated by SurgiBrief — Pre-Operative Intelligence Suite*"
    )
    lines.append(
        "*For decision support only. "
        "Clinical judgment takes precedence at all times.*"
    )

    with open(file_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return file_path


# ── Display ───────────────────────────────────────────────────────────────────

def display_briefing(
    briefing: ORBriefing,
    briefing_data: dict,
    report: RiskReport,
) -> None:
    """Prints briefing summary to console."""
    from rich.panel import Panel

    level_colours = {
        "low": "green",
        "moderate": "yellow",
        "high": "orange3",
        "critical": "red",
    }
    colour = level_colours.get(
        briefing.complexity_level, "white"
    )

    console.print(
        f"\n[bold green]{'=' * 55}[/bold green]"
    )
    console.print(
        f"[bold green] OR Briefing: {briefing.case_id}[/bold green]"
    )
    console.print(
        f"[bold green]{'=' * 55}[/bold green]\n"
    )

    console.print(Panel(
        f"[bold]Patient:[/bold] {briefing.patient_summary}\n\n"
        f"[bold]Procedure:[/bold] {briefing.procedure_summary}\n\n"
        f"[bold]Implant:[/bold] {briefing.implant_summary}\n\n"
        f"[bold]Complexity:[/bold] "
        f"[{colour}]{report.complexity_score}/10 — "
        f"{briefing.complexity_level.upper()}[/{colour}]",
        title="[bold cyan]SurgiBrief OR Briefing[/bold cyan]",
        border_style="cyan",
    ))

    # WHO checklist summary
    confirmed = sum(
        1 for i in briefing.who_checklist
        if i.status == "confirmed"
    )
    flagged = sum(
        1 for i in briefing.who_checklist
        if i.status == "flagged"
    )
    missing = sum(
        1 for i in briefing.who_checklist
        if i.status == "missing"
    )

    console.print(
        f"\n[bold cyan]WHO Checklist Summary[/bold cyan]"
    )
    console.print(
        f"  [green]Confirmed: {confirmed}[/green]  "
        f"[yellow]Flagged: {flagged}[/yellow]  "
        f"[red]Missing: {missing}[/red]"
    )

    # Anticipated challenges
    if briefing.anticipated_challenges:
        console.print(
            "\n[bold yellow]Anticipated Challenges[/bold yellow]"
        )
        for challenge in briefing.anticipated_challenges:
            console.print(f"  ⚠️  {challenge}")

    # Pre-op actions
    pre_op = briefing_data.get("pre_op_checklist_items", [])
    if pre_op:
        console.print(
            "\n[bold yellow]Pre-Op Actions Required[/bold yellow]"
        )
        for action in pre_op:
            console.print(f"  → {action}")

    console.print("")


# ── Batch Runner ──────────────────────────────────────────────────────────────

def run_briefing_pipeline(config: dict) -> list:
    """
    Generates OR briefings for all cases that have
    risk reports in data/reports/.

    Saves JSON and markdown to data/briefings/.
    """
    from rich.progress import track
    from src.core.schemas import (
        PatientProfile, ProcedureDetails,
        DeformityParameters, ImplantPlan, SurgicalCase,
    )

    cases_dir = Path(config["paths"]["cases"])
    reports_dir = Path(config["paths"]["reports"])
    briefings_dir = Path(config["paths"]["briefings"])

    report_files = sorted(
        reports_dir.glob("*_risk_report.json")
    )

    if not report_files:
        console.print(
            "[red]No risk reports found. "
            "Run Step 2 first: python run_analysis.py[/red]"
        )
        return []

    console.print(
        f"\n[bold green]{'=' * 55}[/bold green]"
    )
    console.print(
        "[bold green] SurgiBrief — Briefing Generator[/bold green]"
    )
    console.print(
        f"[bold green]{'=' * 55}[/bold green]"
    )
    console.print(
        f"\n  [cyan]Cases to brief:[/cyan] {len(report_files)}\n"
    )

    briefings = []

    for report_file in track(
        report_files,
        description="  Generating briefings...",
    ):
        case_id = report_file.stem.replace("_risk_report", "")

        # Load case
        case_file = cases_dir / f"{case_id}.json"
        if not case_file.exists():
            console.print(
                f"[yellow]Case file not found: {case_id}[/yellow]"
            )
            continue

        with open(case_file, encoding="utf-8") as f:
            case_data = json.load(f)

        case = SurgicalCase(
            case_id=case_data["case_id"],
            patient=PatientProfile(**case_data["patient"]),
            procedure=ProcedureDetails(**case_data["procedure"]),
            deformity=DeformityParameters(**case_data["deformity"]),
            implant=ImplantPlan(**case_data["implant"]),
            case_style=case_data["case_style"],
            created_at=case_data["created_at"],
        )

        # Load risk report
        with open(report_file, encoding="utf-8") as f:
            report_data = json.load(f)

        risk_flags = [
            type('RiskFlag', (), flag)()
            for flag in report_data.get("risk_flags", [])
        ]

        report = RiskReport(
            case_id=report_data["case_id"],
            complexity_score=report_data["complexity_score"],
            complexity_level=report_data["complexity_level"],
            risk_flags=[
                type('obj', (object,), flag)()
                for flag in report_data.get("risk_flags", [])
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

        # Generate briefing
        briefing, briefing_data = generate_briefing(
            case=case,
            report=report,
            config=config,
        )

        # Save outputs
        save_briefing_json(briefing, briefing_data, briefings_dir)
        save_briefing_markdown(
            briefing, briefing_data, report, briefings_dir
        )
        briefings.append(briefing)

    _print_batch_summary(briefings)
    return briefings


def _print_batch_summary(briefings: list) -> None:
    """Prints batch briefing summary."""
    from collections import Counter
    levels = Counter(b.complexity_level for b in briefings)

    who_flagged = sum(
        sum(1 for i in b.who_checklist if i.status == "flagged")
        for b in briefings
    )

    console.print(
        f"\n[bold green]{'=' * 55}[/bold green]"
    )
    console.print(
        "[bold green] Briefings Complete[/bold green]"
    )
    console.print(
        f"[bold green]{'=' * 55}[/bold green]\n"
    )
    console.print(
        f"  Total briefings:      {len(briefings)}"
    )
    console.print(
        f"  Low complexity:       {levels.get('low', 0)}"
    )
    console.print(
        f"  Moderate complexity:  {levels.get('moderate', 0)}"
    )
    console.print(
        f"  High complexity:      {levels.get('high', 0)}"
    )
    console.print(
        f"  Critical complexity:  {levels.get('critical', 0)}"
    )
    console.print(
        f"  WHO items flagged:    {who_flagged}"
    )
    console.print(
        f"\n  Briefings saved to: data/briefings/\n"
    )


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    from pathlib import Path
    from src.core.schemas import (
        PatientProfile, ProcedureDetails,
        DeformityParameters, ImplantPlan, SurgicalCase,
    )
    from src.risk.scoring_engine import score_case
    from src.risk.analyser import analyse_case

    config = load_config()

    # Load first case
    case_files = sorted(Path("data/cases").glob("*.json"))
    if not case_files:
        console.print(
            "[red]No cases found. Run case generator first.[/red]"
        )
    else:
        with open(case_files[0], encoding="utf-8") as f:
            case_data = json.load(f)

        case = SurgicalCase(
            case_id=case_data["case_id"],
            patient=PatientProfile(**case_data["patient"]),
            procedure=ProcedureDetails(**case_data["procedure"]),
            deformity=DeformityParameters(**case_data["deformity"]),
            implant=ImplantPlan(**case_data["implant"]),
            case_style=case_data["case_style"],
            created_at=case_data["created_at"],
        )

        console.print(
            f"\n[bold cyan]Testing briefing generator: "
            f"{case.case_id}[/bold cyan]"
        )

        # Score and analyse
        scoring_result = score_case(case)
        report, analysis = analyse_case(
            case, scoring_result, config
        )

        # Generate briefing
        briefing, briefing_data = generate_briefing(
            case, report, config
        )

        display_briefing(briefing, briefing_data, report)

        # Save
        briefings_dir = Path(config["paths"]["briefings"])
        json_path = save_briefing_json(
            briefing, briefing_data, briefings_dir
        )
        md_path = save_briefing_markdown(
            briefing, briefing_data, report, briefings_dir
        )

        console.print(f"[dim]JSON: {json_path}[/dim]")
        console.print(f"[dim]Markdown: {md_path}[/dim]")