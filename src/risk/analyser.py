"""
SurgiBrief
src/risk/analyser.py

LLM-powered risk analysis layer.

Takes rule-based scoring results and generates:
  - Narrative risk summary
  - Anaesthetic considerations
  - Plan modification suggestions
  - Pre-op action items
  - Intraoperative alerts
  - Post-op considerations

Design principle:
  Rules score. LLM explains.
  The LLM cannot change the score —
  it can only contextualise and communicate it.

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
from src.core.schemas import SurgicalCase, RiskFlag, RiskReport

console = Console()


# ── Prompt Loader ─────────────────────────────────────────────────────────────

def load_prompt(
    path: str = "prompts/risk_analysis_prompt.txt",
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

def build_analysis_context(
    case: SurgicalCase,
    scoring_result: dict,
) -> str:
    """
    Builds the context string for the LLM risk analysis.
    Summarises the case and scoring result clearly.
    """
    p = case.patient
    proc = case.procedure
    implant = case.implant
    deformity = case.deformity

    flags = scoring_result["risk_flags"]

    # Format risk flags
    flag_lines = []
    for flag in flags:
        flag_lines.append(
            f"  [{flag.severity.upper()}] {flag.factor} "
            f"(+{flag.score_contribution} points)\n"
            f"    Recommendation: {flag.recommendation}"
        )
    flags_text = "\n".join(flag_lines) if flag_lines else "  None identified"

    # Format missing information
    missing = scoring_result.get("missing_information", [])
    missing_text = (
        "\n".join(f"  - {m}" for m in missing)
        if missing else "  None"
    )

    return f"""SURGICAL CASE RISK ASSESSMENT
==============================

CASE ID: {case.case_id}
PROCEDURE: {proc.procedure_type.replace('_', ' ').title()}
LATERALITY: {proc.laterality}
SURGEON GRADE: {proc.surgeon_grade}
HOSPITAL SETTING: {proc.hospital_setting}

COMPLEXITY SCORE: {scoring_result['complexity_score']}/10
COMPLEXITY LEVEL: {scoring_result['complexity_level'].upper()}

PATIENT PROFILE:
  Age: {p.age} years
  Sex: {p.sex}
  BMI: {p.bmi}
  ASA Grade: {p.asa_grade}
  Diabetes: {p.diabetes} ({p.diabetes_type or 'type not specified'})
  Hypertension: {p.hypertension}
  Anticoagulation: {p.anticoagulation} ({p.anticoagulation_agent or 'agent not specified'})
  Osteoporosis: {p.osteoporosis}
  Previous ipsilateral surgery: {p.previous_ipsilateral_surgery}
  Renal impairment: {p.renal_impairment}
  Cardiac history: {p.cardiac_history}
  Known allergies: {', '.join(p.known_allergies) if p.known_allergies else 'None'}

DEFORMITY PARAMETERS:
  Varus/Valgus: {deformity.varus_valgus_degrees} degrees
  Fixed flexion deformity: {deformity.fixed_flexion_deformity} degrees
  Leg length discrepancy: {deformity.leg_length_discrepancy_mm} mm
  Bone loss: {deformity.bone_loss_present} ({deformity.bone_loss_grade or 'N/A'} at {deformity.bone_loss_location or 'N/A'})

IMPLANT PLAN:
  Manufacturer: {implant.manufacturer}
  System: {implant.system}
  Fixation: {implant.fixation_method}
  Bearing type: {implant.bearing_type or 'N/A'}
  Patella resurfacing: {implant.patella_resurfacing_planned}
  Alignment technique: {implant.alignment_technique or 'N/A'}
  Navigation planned: {proc.navigation_planned} ({proc.navigation_system or 'N/A'})
  Revision: {proc.is_revision} ({proc.revision_reason or 'N/A'})

IDENTIFIED RISK FLAGS:
{flags_text}

MISSING INFORMATION:
{missing_text}

Based on this risk assessment, generate a clinical narrative
for the surgical team. Return ONLY valid JSON."""


# ── Fallback Analysis ─────────────────────────────────────────────────────────

def _fallback_analysis(
    scoring_result: dict,
    case: SurgicalCase,
) -> dict:
    """
    Generates a minimal fallback analysis if LLM fails.
    Ensures the pipeline always produces output.
    """
    flags = scoring_result["risk_flags"]
    level = scoring_result["complexity_level"]
    score = scoring_result["complexity_score"]

    high_flags = [
        f for f in flags
        if f.severity in ("high", "critical")
    ]

    return {
        "narrative_summary": (
            f"This is a {level} complexity case "
            f"(score {score}/10) with "
            f"{len(flags)} identified risk factors. "
            f"{'Particular attention required for: ' + ', '.join(f.factor for f in high_flags[:2]) + '.' if high_flags else 'No critical risk factors identified.'} "
            f"Standard perioperative protocols apply."
        ),
        "anaesthetic_considerations": (
            f"ASA grade {case.patient.asa_grade} patient. "
            f"{'Anticoagulation management required. ' if case.patient.anticoagulation else ''}"
            f"{'Difficult airway assessment recommended given BMI.' if case.patient.bmi > 35 else ''}"
        ),
        "plan_modifications": [
            f.recommendation
            for f in high_flags[:3]
        ],
        "key_concerns": [
            f.factor for f in high_flags[:3]
        ],
        "pre_op_actions_required": scoring_result.get(
            "missing_information", []
        ),
        "intraoperative_alerts": [
            f.factor for f in flags
            if f.severity == "critical"
        ],
        "post_op_considerations": [
            "Standard post-operative monitoring protocol",
            "VTE prophylaxis as per local protocol",
        ],
    }


# ── Core Analyser ─────────────────────────────────────────────────────────────

def analyse_case(
    case: SurgicalCase,
    scoring_result: dict,
    config: dict,
) -> RiskReport:
    """
    Runs LLM analysis on a scored surgical case.

    Takes the rule-based scoring result and generates
    a narrative risk report using the LLM.

    Args:
        case:           SurgicalCase dataclass
        scoring_result: Output from scoring_engine.score_case()
        config:         Config dict

    Returns:
        RiskReport dataclass
    """
    system_prompt = load_prompt()
    context = build_analysis_context(case, scoring_result)

    console.print(
        f"[dim]Analysing case {case.case_id} "
        f"(complexity: {scoring_result['complexity_score']}/10)...[/dim]"
    )

    client = get_client(config)

    try:
        raw_response = client.complete(system_prompt, context)
        analysis = parse_json_response(raw_response)
    except Exception as e:
        console.print(
            f"[yellow]LLM analysis failed for {case.case_id}: {e}. "
            f"Using fallback.[/yellow]"
        )
        analysis = _fallback_analysis(scoring_result, case)

    # Build RiskReport
    risk_flags = [
        RiskFlag(
            category=f.category,
            factor=f.factor,
            severity=f.severity,
            score_contribution=f.score_contribution,
            recommendation=f.recommendation,
            evidence_basis=f.evidence_basis,
        )
        for f in scoring_result["risk_flags"]
    ]

    report = RiskReport(
        case_id=case.case_id,
        complexity_score=scoring_result["complexity_score"],
        complexity_level=scoring_result["complexity_level"],
        risk_flags=risk_flags,
        narrative_summary=analysis.get(
            "narrative_summary", ""
        ),
        anaesthetic_considerations=analysis.get(
            "anaesthetic_considerations", ""
        ),
        plan_modifications=analysis.get(
            "plan_modifications", []
        ),
        missing_information=scoring_result.get(
            "missing_information", []
        ),
        generated_at=datetime.now().isoformat(),
        model_used=client.provider_name(),
    )

    return report, analysis


# ── Save Report ───────────────────────────────────────────────────────────────

def save_risk_report(
    report: RiskReport,
    analysis: dict,
    output_dir: Path,
) -> Path:
    """
    Saves the risk report to JSON.
    Includes both structured report and full LLM analysis.
    """
    output_dir.mkdir(parents=True, exist_ok=True)
    file_path = output_dir / f"{report.case_id}_risk_report.json"

    output = {
        **asdict(report),
        "extended_analysis": analysis,
    }

    with open(file_path, "w", encoding="utf-8") as f:
        json.dump(output, f, indent=2)

    return file_path


# ── Display ───────────────────────────────────────────────────────────────────

def display_risk_report(
    report: RiskReport,
    analysis: dict,
) -> None:
    """Prints a rich risk report summary to console."""
    from rich.panel import Panel
    from rich.table import Table

    level_colours = {
        "low": "green",
        "moderate": "yellow",
        "high": "orange3",
        "critical": "red",
    }
    colour = level_colours.get(report.complexity_level, "white")

    console.print(
        f"\n[bold green]{'=' * 55}[/bold green]"
    )
    console.print(
        f"[bold green] Risk Report: {report.case_id}[/bold green]"
    )
    console.print(
        f"[bold green]{'=' * 55}[/bold green]\n"
    )

    # Score panel
    console.print(Panel(
        f"[bold]Complexity Score:[/bold] "
        f"[{colour}]{report.complexity_score}/10 — "
        f"{report.complexity_level.upper()}[/{colour}]\n\n"
        f"[bold]Risk Flags:[/bold] {len(report.risk_flags)}\n"
        f"[bold]Model:[/bold] {report.model_used}",
        title="[bold cyan]SurgiBrief Risk Assessment[/bold cyan]",
        border_style="cyan",
    ))

    # Narrative
    console.print("\n[bold cyan]Clinical Narrative[/bold cyan]")
    console.print(report.narrative_summary)

    # Anaesthetic considerations
    if report.anaesthetic_considerations:
        console.print(
            "\n[bold cyan]Anaesthetic Considerations[/bold cyan]"
        )
        console.print(report.anaesthetic_considerations)

    # Risk flags table
    if report.risk_flags:
        console.print("\n[bold cyan]Risk Flags[/bold cyan]")
        table = Table(
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Category", width=12)
        table.add_column("Factor", width=35)
        table.add_column("Severity", width=10)
        table.add_column("+Score", width=7)

        severity_colours = {
            "critical": "red",
            "high": "orange3",
            "moderate": "yellow",
            "low": "green",
        }

        for flag in report.risk_flags:
            c = severity_colours.get(flag.severity, "white")
            table.add_row(
                flag.category,
                flag.factor[:35],
                f"[{c}]{flag.severity}[/{c}]",
                str(flag.score_contribution),
            )
        console.print(table)

    # Plan modifications
    mods = analysis.get("plan_modifications", [])
    if mods:
        console.print(
            "\n[bold cyan]Plan Modifications Suggested[/bold cyan]"
        )
        for mod in mods:
            console.print(f"  → {mod}")

    # Pre-op actions
    actions = analysis.get("pre_op_actions_required", [])
    if actions:
        console.print(
            "\n[bold yellow]Pre-Op Actions Required[/bold yellow]"
        )
        for action in actions:
            console.print(f"  ⚠️  {action}")

    # Intraoperative alerts
    alerts = analysis.get("intraoperative_alerts", [])
    if alerts:
        console.print(
            "\n[bold red]Intraoperative Alerts[/bold red]"
        )
        for alert in alerts:
            console.print(f"  🔴 {alert}")

    # Missing information
    if report.missing_information:
        console.print(
            "\n[bold yellow]Missing Information[/bold yellow]"
        )
        for item in report.missing_information:
            console.print(f"  ❓ {item}")

    console.print("")


# ── Batch Runner ──────────────────────────────────────────────────────────────

def run_analysis_pipeline(config: dict) -> list:
    """
    Runs risk scoring and LLM analysis on all cases.

    Loads all cases from data/cases/,
    scores each with the rule-based engine,
    analyses each with the LLM,
    saves reports to data/reports/.

    Returns list of RiskReport objects.
    """
    from src.risk.scoring_engine import score_case
    from rich.progress import track

    cases_dir = Path(config["paths"]["cases"])
    reports_dir = Path(config["paths"]["reports"])
    case_files = sorted(cases_dir.glob("*.json"))

    if not case_files:
        console.print(
            "[red]No cases found. "
            "Run case generator first.[/red]"
        )
        return []

    console.print(
        f"\n[bold green]{'=' * 55}[/bold green]"
    )
    console.print(
        "[bold green] SurgiBrief — Risk Analysis Pipeline[/bold green]"
    )
    console.print(
        f"[bold green]{'=' * 55}[/bold green]"
    )
    console.print(
        f"\n  [cyan]Cases to analyse:[/cyan] {len(case_files)}"
    )
    console.print(
        f"  [cyan]Model:[/cyan] "
        f"{config['model']['provider']} / "
        f"{config['model'][config['model']['provider']]['model']}\n"
    )

    from src.core.schemas import (
        PatientProfile, ProcedureDetails,
        DeformityParameters, ImplantPlan, SurgicalCase,
    )

    reports = []

    for case_file in track(
        case_files,
        description="  Analysing cases...",
    ):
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

        # Score
        scoring_result = score_case(case)

        # Analyse
        report, analysis = analyse_case(
            case=case,
            scoring_result=scoring_result,
            config=config,
        )

        # Save
        save_risk_report(report, analysis, reports_dir)
        reports.append(report)

    # Summary
    _print_batch_summary(reports)
    return reports


def _print_batch_summary(reports: list) -> None:
    """Prints batch analysis summary."""
    from collections import Counter
    levels = Counter(r.complexity_level for r in reports)
    avg_score = sum(r.complexity_score for r in reports) / len(reports)

    console.print(
        f"\n[bold green]{'=' * 55}[/bold green]"
    )
    console.print(
        "[bold green] Analysis Complete[/bold green]"
    )
    console.print(
        f"[bold green]{'=' * 55}[/bold green]\n"
    )
    console.print(f"  Total cases analysed: {len(reports)}")
    console.print(f"  Average complexity:   {avg_score:.1f}/10")
    console.print(f"  Low complexity:       {levels.get('low', 0)}")
    console.print(f"  Moderate complexity:  {levels.get('moderate', 0)}")
    console.print(f"  High complexity:      {levels.get('high', 0)}")
    console.print(f"  Critical complexity:  {levels.get('critical', 0)}")
    console.print(f"\n  Reports saved to: data/reports/\n")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    from pathlib import Path
    from src.core.schemas import (
        PatientProfile, ProcedureDetails,
        DeformityParameters, ImplantPlan, SurgicalCase,
    )
    from src.risk.scoring_engine import score_case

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
            f"\n[bold cyan]Testing risk analyser on: "
            f"{case.case_id}[/bold cyan]"
        )

        scoring_result = score_case(case)
        report, analysis = analyse_case(case, scoring_result, config)
        display_risk_report(report, analysis)

        # Save
        reports_dir = Path(config["paths"]["reports"])
        path = save_risk_report(report, analysis, reports_dir)
        console.print(f"[dim]Report saved: {path}[/dim]")