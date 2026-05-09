"""
SurgiBrief
src/risk/scoring_engine.py

Rule-based surgical risk scoring engine.

Design principle:
  Rules are deterministic and auditable.
  The LLM explains the rules in natural language.
  The engine cannot hallucinate a risk score.

Scoring logic is based on published evidence for
orthopaedic surgical risk factors including:
  - NICE guidelines for perioperative care
  - Published TKR/THR complication predictors
  - ASA physical status classification
  - WHO Surgical Safety Checklist guidance

Author: S Xie
"""

from dataclasses import dataclass
from datetime import datetime
from src.core.schemas import SurgicalCase, RiskFlag


# ── Risk Scoring Rules ────────────────────────────────────────────────────────

def score_patient_factors(case: SurgicalCase) -> list:
    """
    Scores patient-related risk factors.
    Returns list of RiskFlag objects.
    """
    flags = []
    p = case.patient

    # BMI
    if p.bmi >= 40:
        flags.append(RiskFlag(
            category="patient",
            factor=f"Morbid obesity (BMI {p.bmi})",
            severity="high",
            score_contribution=2,
            recommendation=(
                "Consider optimisation prior to surgery. "
                "Discuss with anaesthetics. "
                "Ensure bariatric equipment available."
            ),
            evidence_basis=(
                "BMI >40 associated with significantly increased "
                "risk of wound complications, DVT, and implant "
                "failure in TKR/THR (NICE NG45)."
            ),
        ))
    elif p.bmi >= 35:
        flags.append(RiskFlag(
            category="patient",
            factor=f"Obesity (BMI {p.bmi})",
            severity="moderate",
            score_contribution=1,
            recommendation=(
                "Document BMI-related risks in consent. "
                "Ensure appropriate equipment."
            ),
            evidence_basis=(
                "BMI 35-40 associated with increased wound "
                "complication and revision risk."
            ),
        ))

    # ASA grade
    if p.asa_grade == 4:
        flags.append(RiskFlag(
            category="patient",
            factor=f"ASA grade IV — severe systemic disease",
            severity="critical",
            score_contribution=3,
            recommendation=(
                "Senior anaesthetic review mandatory. "
                "Consider HDU/ICU bed availability. "
                "Multidisciplinary pre-op assessment required."
            ),
            evidence_basis=(
                "ASA IV associated with significantly elevated "
                "perioperative mortality and major complication risk."
            ),
        ))
    elif p.asa_grade == 3:
        flags.append(RiskFlag(
            category="patient",
            factor=f"ASA grade III — significant systemic disease",
            severity="high",
            score_contribution=1,
            recommendation=(
                "Anaesthetic pre-assessment required. "
                "Optimise comorbidities before surgery."
            ),
            evidence_basis=(
                "ASA III associated with increased perioperative "
                "risk requiring careful pre-operative optimisation."
            ),
        ))

    # Diabetes
    if p.diabetes and p.diabetes_type == "type_1":
        flags.append(RiskFlag(
            category="patient",
            factor="Type 1 diabetes mellitus",
            severity="high",
            score_contribution=2,
            recommendation=(
                "Endocrinology review pre-operatively. "
                "Variable rate insulin infusion protocol. "
                "Enhanced wound surveillance post-operatively."
            ),
            evidence_basis=(
                "Type 1 diabetes associated with increased surgical "
                "site infection, poor wound healing, and longer "
                "hospital stay in arthroplasty."
            ),
        ))
    elif p.diabetes:
        flags.append(RiskFlag(
            category="patient",
            factor="Type 2 diabetes mellitus",
            severity="moderate",
            score_contribution=1,
            recommendation=(
                "Check HbA1c — target <69 mmol/mol before elective "
                "surgery. Diabetes team review if poorly controlled."
            ),
            evidence_basis=(
                "Type 2 diabetes associated with increased infection "
                "risk and slower rehabilitation in arthroplasty."
            ),
        ))

    # Anticoagulation
    if p.anticoagulation and p.anticoagulation_agent:
        flags.append(RiskFlag(
            category="patient",
            factor=f"Active anticoagulation ({p.anticoagulation_agent})",
            severity="high",
            score_contribution=1,
            recommendation=(
                f"Bridging protocol required for {p.anticoagulation_agent}. "
                "Haematology review if complex. "
                "Confirm hold/bridge plan with prescriber."
            ),
            evidence_basis=(
                "Active anticoagulation requires perioperative "
                "management to balance bleeding and thrombotic risk."
            ),
        ))

    # Osteoporosis
    if p.osteoporosis:
        flags.append(RiskFlag(
            category="patient",
            factor="Osteoporosis",
            severity="moderate",
            score_contribution=1,
            recommendation=(
                "Consider cemented fixation. "
                "Bone quality assessment intraoperatively. "
                "Post-op bone protection therapy review."
            ),
            evidence_basis=(
                "Osteoporosis increases risk of periprosthetic "
                "fracture and may compromise cementless fixation."
            ),
        ))

    # Previous ipsilateral surgery
    if p.previous_ipsilateral_surgery:
        detail = p.previous_surgery_detail or "previous surgery"
        flags.append(RiskFlag(
            category="patient",
            factor=f"Previous ipsilateral surgery ({detail})",
            severity="moderate",
            score_contribution=2,
            recommendation=(
                "Review previous operative notes. "
                "Anticipate altered anatomy and scar tissue. "
                "Previous implant removal may be required."
            ),
            evidence_basis=(
                "Previous ipsilateral surgery increases operative "
                "complexity, risk of neurovascular injury, and "
                "operative time."
            ),
        ))

    # Renal impairment
    if p.renal_impairment:
        flags.append(RiskFlag(
            category="patient",
            factor="Renal impairment",
            severity="moderate",
            score_contribution=1,
            recommendation=(
                "Nephrology review pre-operatively. "
                "Avoid nephrotoxic agents perioperatively. "
                "Monitor fluid balance carefully."
            ),
            evidence_basis=(
                "Renal impairment increases perioperative risk "
                "and may affect antibiotic and analgesic choices."
            ),
        ))

    # Cardiac history
    if p.cardiac_history:
        flags.append(RiskFlag(
            category="patient",
            factor="Significant cardiac history",
            severity="moderate",
            score_contribution=1,
            recommendation=(
                "Cardiology review if recent cardiac event. "
                "ECG and functional assessment pre-operatively. "
                "Continue cardiac medications perioperatively."
            ),
            evidence_basis=(
                "Cardiac history increases perioperative cardiac "
                "event risk — requires pre-operative optimisation."
            ),
        ))

    # Allergies
    if p.known_allergies:
        allergy_str = ", ".join(p.known_allergies)
        flags.append(RiskFlag(
            category="patient",
            factor=f"Known allergies: {allergy_str}",
            severity="moderate",
            score_contribution=0,
            recommendation=(
                f"Confirm allergy status and document. "
                f"Avoid {allergy_str} in perioperative medications. "
                f"Alert anaesthetic team."
            ),
            evidence_basis=(
                "Documented allergies require perioperative "
                "medication adjustment to prevent adverse reactions."
            ),
        ))

    return flags


def score_procedure_factors(case: SurgicalCase) -> list:
    """
    Scores procedure-related risk factors.
    Returns list of RiskFlag objects.
    """
    flags = []
    proc = case.procedure
    deformity = case.deformity

    # Revision surgery
    if proc.is_revision:
        reason = proc.revision_reason or "unspecified reason"
        flags.append(RiskFlag(
            category="procedure",
            factor=f"Revision surgery ({reason})",
            severity="high",
            score_contribution=3,
            recommendation=(
                "Senior/consultant surgeon required. "
                "Revision implant inventory confirmed. "
                "Extended operative time anticipated. "
                "Consider cell salvage."
            ),
            evidence_basis=(
                "Revision arthroplasty carries significantly higher "
                "risk of complications, blood loss, and extended "
                "operative time compared to primary procedures."
            ),
        ))

    # Bilateral simultaneous
    if proc.laterality == "bilateral":
        flags.append(RiskFlag(
            category="procedure",
            factor="Bilateral simultaneous procedure",
            severity="high",
            score_contribution=2,
            recommendation=(
                "Two surgical teams recommended. "
                "HDU bed availability confirmed. "
                "Enhanced VTE prophylaxis protocol. "
                "Extended anaesthetic time — discuss with anaesthetics."
            ),
            evidence_basis=(
                "Simultaneous bilateral arthroplasty associated with "
                "increased blood loss, VTE risk, and cardiac events "
                "compared to staged procedures."
            ),
        ))

    # Varus deformity
    vv = deformity.varus_valgus_degrees
    if vv > 15:
        flags.append(RiskFlag(
            category="procedure",
            factor=f"Severe varus deformity ({vv} degrees)",
            severity="high",
            score_contribution=2,
            recommendation=(
                "Constrained implant may be required. "
                "Medial soft tissue release planned. "
                "Consultant surgeon recommended."
            ),
            evidence_basis=(
                "Varus deformity >15 degrees significantly increases "
                "operative complexity and risk of ligament imbalance."
            ),
        ))
    elif vv > 8:
        flags.append(RiskFlag(
            category="procedure",
            factor=f"Moderate varus deformity ({vv} degrees)",
            severity="moderate",
            score_contribution=1,
            recommendation=(
                "Medial soft tissue release anticipated. "
                "Ensure constrained insert available."
            ),
            evidence_basis=(
                "Varus deformity >8 degrees requires careful "
                "soft tissue balancing."
            ),
        ))

    # Valgus deformity
    if vv < -10:
        flags.append(RiskFlag(
            category="procedure",
            factor=f"Severe valgus deformity ({abs(vv)} degrees)",
            severity="high",
            score_contribution=2,
            recommendation=(
                "Lateral soft tissue release planned. "
                "Peroneal nerve monitoring considered. "
                "Constrained implant may be required."
            ),
            evidence_basis=(
                "Valgus deformity >10 degrees increases risk of "
                "peroneal nerve injury and ligament imbalance."
            ),
        ))

    # Fixed flexion deformity
    ffd = deformity.fixed_flexion_deformity
    if ffd > 20:
        flags.append(RiskFlag(
            category="procedure",
            factor=f"Severe fixed flexion deformity ({ffd} degrees)",
            severity="high",
            score_contribution=2,
            recommendation=(
                "Posterior capsular release planned. "
                "Distal femoral resection adjustment required. "
                "Post-op extension splinting protocol."
            ),
            evidence_basis=(
                "Fixed flexion deformity >20 degrees significantly "
                "increases operative complexity and risk of "
                "incomplete correction."
            ),
        ))
    elif ffd > 10:
        flags.append(RiskFlag(
            category="procedure",
            factor=f"Moderate fixed flexion deformity ({ffd} degrees)",
            severity="moderate",
            score_contribution=1,
            recommendation=(
                "Posterior capsular release may be required. "
                "Assess correction intraoperatively."
            ),
            evidence_basis=(
                "Fixed flexion deformity >10 degrees requires "
                "careful intraoperative assessment."
            ),
        ))

    # Bone loss
    if deformity.bone_loss_present:
        grade = deformity.bone_loss_grade or "ungraded"
        location = deformity.bone_loss_location or "unspecified"
        severity = (
            "high" if grade == "severe"
            else "moderate"
        )
        score = 2 if grade == "severe" else 1
        flags.append(RiskFlag(
            category="procedure",
            factor=f"Bone loss — {grade} at {location}",
            severity=severity,
            score_contribution=score,
            recommendation=(
                "Augments or bone graft available in theatre. "
                "Revision implant inventory available. "
                "Intraoperative bone quality assessment planned."
            ),
            evidence_basis=(
                "Bone loss increases operative complexity and "
                "may require augmentation or revision implants."
            ),
        ))

    # Registrar operating without navigation on complex case
    if (
        proc.surgeon_grade in ("registrar", "fellow")
        and not proc.navigation_planned
        and (abs(vv) > 10 or ffd > 15)
    ):
        flags.append(RiskFlag(
            category="procedure",
            factor=(
                "Complex deformity without navigation — "
                f"{proc.surgeon_grade} operating"
            ),
            severity="high",
            score_contribution=1,
            recommendation=(
                "Consider navigation or robotic assistance. "
                "Consultant supervision recommended. "
                "Review case complexity with supervising consultant."
            ),
            evidence_basis=(
                "Navigation improves alignment accuracy in complex "
                "deformity cases, particularly for less experienced "
                "surgeons."
            ),
        ))

    return flags


def score_implant_factors(case: SurgicalCase) -> list:
    """
    Scores implant-related risk factors.
    Returns list of RiskFlag objects.
    """
    flags = []
    implant = case.implant
    patient = case.patient
    deformity = case.deformity

    # Cementless fixation in osteoporosis
    if implant.fixation_method == "cementless" and patient.osteoporosis:
        flags.append(RiskFlag(
            category="implant",
            factor="Cementless fixation planned in osteoporotic bone",
            severity="high",
            score_contribution=2,
            recommendation=(
                "Strongly consider cemented fixation. "
                "Discuss fixation strategy with surgeon. "
                "Cemented implants available as backup."
            ),
            evidence_basis=(
                "Cementless fixation in osteoporotic bone is "
                "associated with increased risk of early aseptic "
                "loosening and periprosthetic fracture."
            ),
        ))

    # Cementless in elderly high BMI
    if (
        implant.fixation_method == "cementless"
        and patient.age > 75
        and patient.bmi > 35
    ):
        flags.append(RiskFlag(
            category="implant",
            factor=(
                "Cementless fixation — elderly patient "
                f"(age {patient.age}) with high BMI ({patient.bmi})"
            ),
            severity="moderate",
            score_contribution=1,
            recommendation=(
                "Review fixation strategy. "
                "Consider hybrid or cemented fixation."
            ),
            evidence_basis=(
                "Cementless fixation in elderly obese patients "
                "carries higher risk of early failure."
            ),
        ))

    # Severe bone loss without revision inventory
    if (
        deformity.bone_loss_present
        and deformity.bone_loss_grade == "severe"
        and not implant.trial_sizes_available
    ):
        flags.append(RiskFlag(
            category="implant",
            factor="Severe bone loss — revision inventory not confirmed",
            severity="critical",
            score_contribution=2,
            recommendation=(
                "Confirm revision implant inventory before proceeding. "
                "Augments and stems must be available in theatre."
            ),
            evidence_basis=(
                "Severe bone loss may require revision implants "
                "intraoperatively — unavailability causes case "
                "abandonment or suboptimal reconstruction."
            ),
        ))

    return flags


# ── Score Aggregator ──────────────────────────────────────────────────────────

def compute_complexity_score(flags: list) -> int:
    """
    Computes total complexity score from all risk flags.
    Caps at 10.
    """
    total = sum(f.score_contribution for f in flags)
    return min(total, 10)


def classify_complexity(score: int) -> str:
    """Classifies complexity score into level."""
    if score <= 3:
        return "low"
    elif score <= 6:
        return "moderate"
    elif score <= 8:
        return "high"
    else:
        return "critical"


# ── Main Scoring Function ─────────────────────────────────────────────────────

def score_case(case: SurgicalCase) -> dict:
    """
    Runs the full rule-based risk scoring engine on a surgical case.

    Returns a dict containing:
      - all risk flags
      - complexity score
      - complexity level
      - missing information items

    This output feeds directly into the LLM analysis layer
    in Step 2.

    Args:
        case: SurgicalCase dataclass

    Returns:
        dict with scoring results
    """
    # Run all scoring rules
    patient_flags = score_patient_factors(case)
    procedure_flags = score_procedure_factors(case)
    implant_flags = score_implant_factors(case)

    all_flags = patient_flags + procedure_flags + implant_flags

    # Compute score
    score = compute_complexity_score(all_flags)
    level = classify_complexity(score)

    # Identify missing information
    missing = _identify_missing_information(case)

    return {
        "case_id": case.case_id,
        "complexity_score": score,
        "complexity_level": level,
        "risk_flags": all_flags,
        "patient_flags": patient_flags,
        "procedure_flags": procedure_flags,
        "implant_flags": implant_flags,
        "missing_information": missing,
        "scored_at": datetime.now().isoformat(),
    }


def _identify_missing_information(case: SurgicalCase) -> list:
    """
    Identifies important missing information in the surgical plan.
    These become action items in the OR briefing.
    """
    missing = []
    p = case.patient
    proc = case.procedure
    implant = case.implant

    if p.diabetes and not p.diabetes_type:
        missing.append("Diabetes type not specified")

    if p.anticoagulation and not p.anticoagulation_agent:
        missing.append("Anticoagulation agent not specified")

    if proc.is_revision and not proc.revision_reason:
        missing.append("Revision reason not documented")

    if proc.navigation_planned and not proc.navigation_system:
        missing.append("Navigation system not specified")

    if not implant.trial_sizes_available:
        missing.append(
            "Trial implant size availability not confirmed"
        )

    if p.known_allergies and p.asa_grade >= 3:
        missing.append(
            "Allergy management plan not documented "
            "for high ASA grade patient"
        )

    return missing


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json
    from pathlib import Path
    from rich.console import Console
    from rich.table import Table

    console = Console()

    # Load first available case
    case_files = sorted(Path("data/cases").glob("*.json"))
    if not case_files:
        console.print(
            "[red]No cases found. Run case generator first.[/red]"
        )
    else:
        with open(case_files[0], encoding="utf-8") as f:
            case_data = json.load(f)

        # Reconstruct case from dict
        from src.core.schemas import (
            PatientProfile, ProcedureDetails,
            DeformityParameters, ImplantPlan, SurgicalCase
        )

        case = SurgicalCase(
            case_id=case_data["case_id"],
            patient=PatientProfile(**case_data["patient"]),
            procedure=ProcedureDetails(**case_data["procedure"]),
            deformity=DeformityParameters(**case_data["deformity"]),
            implant=ImplantPlan(**case_data["implant"]),
            case_style=case_data["case_style"],
            created_at=case_data["created_at"],
        )

        result = score_case(case)

        console.print(
            f"\n[bold cyan]Risk Score: {case.case_id}[/bold cyan]"
        )
        console.print(
            f"Complexity: [bold]{result['complexity_score']}/10 "
            f"— {result['complexity_level'].upper()}[/bold]"
        )
        console.print(
            f"Risk flags: {len(result['risk_flags'])}\n"
        )

        table = Table(
            show_header=True,
            header_style="bold cyan",
        )
        table.add_column("Category", width=12)
        table.add_column("Factor", width=35)
        table.add_column("Severity", width=10)
        table.add_column("Score +", width=8)

        severity_colours = {
            "critical": "red",
            "high": "orange3",
            "moderate": "yellow",
            "low": "green",
        }

        for flag in result["risk_flags"]:
            colour = severity_colours.get(flag.severity, "white")
            table.add_row(
                flag.category,
                flag.factor[:35],
                f"[{colour}]{flag.severity}[/{colour}]",
                str(flag.score_contribution),
            )

        console.print(table)

        if result["missing_information"]:
            console.print(
                "\n[bold yellow]Missing Information:[/bold yellow]"
            )
            for item in result["missing_information"]:
                console.print(f"  ⚠️  {item}")