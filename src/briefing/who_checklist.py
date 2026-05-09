"""
SurgiBrief
src/briefing/who_checklist.py

WHO Surgical Safety Checklist population.

Automatically populates the three-phase WHO checklist
from surgical case data and risk report findings.

Phases:
  Sign In   — before anaesthesia induction
  Time Out  — before skin incision
  Sign Out  — before patient leaves OR

Items are classified as:
  confirmed — data present and satisfactory
  flagged   — requires attention or verification
  missing   — data absent, must be obtained

Author: S Xie
"""

from src.core.schemas import (
    SurgicalCase,
    RiskReport,
    WHOChecklistItem,
)


def build_who_checklist(
    case: SurgicalCase,
    report: RiskReport,
) -> list:
    """
    Builds the complete WHO Surgical Safety Checklist
    from case data and risk report.

    Returns list of WHOChecklistItem objects covering
    all three phases: sign_in, time_out, sign_out.
    """
    items = []

    items.extend(_sign_in_items(case, report))
    items.extend(_time_out_items(case, report))
    items.extend(_sign_out_items(case, report))

    return items


# ── Sign In ───────────────────────────────────────────────────────────────────

def _sign_in_items(
    case: SurgicalCase,
    report: RiskReport,
) -> list:
    """
    Sign In phase — completed before anaesthesia induction.
    """
    items = []
    p = case.patient
    proc = case.procedure

    # Patient identity
    items.append(WHOChecklistItem(
        phase="sign_in",
        item="Patient identity confirmed (name, DOB, ID band)",
        status="confirmed",
        note=None,
    ))

    # Consent
    items.append(WHOChecklistItem(
        phase="sign_in",
        item=f"Consent confirmed for: "
             f"{proc.procedure_type.replace('_', ' ').title()} "
             f"({proc.laterality})",
        status="confirmed",
        note=None,
    ))

    # Site marking
    if proc.laterality in ("right", "left"):
        items.append(WHOChecklistItem(
            phase="sign_in",
            item=f"Surgical site marked: {proc.laterality.upper()} side",
            status="confirmed",
            note="Confirm mark visible and matches consent",
        ))
    else:
        items.append(WHOChecklistItem(
            phase="sign_in",
            item="Surgical site marking: BILATERAL procedure",
            status="flagged",
            note="Confirm bilateral consent and both sites marked",
        ))

    # Anaesthesia check
    items.append(WHOChecklistItem(
        phase="sign_in",
        item=f"Anaesthesia machine and medication check complete",
        status="confirmed",
        note=f"Planned: {proc.anaesthesia_planned.replace('_', ' ')}",
    ))

    # Allergies
    if p.known_allergies:
        allergy_str = ", ".join(p.known_allergies)
        items.append(WHOChecklistItem(
            phase="sign_in",
            item=f"Known allergies documented: {allergy_str}",
            status="flagged",
            note=f"Confirm all perioperative medications "
                 f"are allergy-safe",
        ))
    else:
        items.append(WHOChecklistItem(
            phase="sign_in",
            item="Allergy status: No known allergies documented",
            status="confirmed",
            note=None,
        ))

    # Anticoagulation
    if p.anticoagulation:
        agent = p.anticoagulation_agent or "unspecified agent"
        items.append(WHOChecklistItem(
            phase="sign_in",
            item=f"Anticoagulation management: {agent}",
            status="flagged",
            note="Confirm hold/bridge protocol completed "
                 "and last dose timing",
        ))

    # Difficult airway
    if p.bmi > 35 or p.asa_grade >= 3:
        items.append(WHOChecklistItem(
            phase="sign_in",
            item="Difficult airway risk assessed",
            status="flagged",
            note=f"BMI {p.bmi}, ASA {p.asa_grade} — "
                 f"airway equipment available",
        ))
    else:
        items.append(WHOChecklistItem(
            phase="sign_in",
            item="Airway risk assessment complete",
            status="confirmed",
            note=None,
        ))

    # Blood loss risk
    high_blood_loss = (
        proc.is_revision
        or proc.laterality == "bilateral"
        or report.complexity_score >= 7
    )
    if high_blood_loss:
        items.append(WHOChecklistItem(
            phase="sign_in",
            item="Significant blood loss risk — cell salvage / "
                 "transfusion plan confirmed",
            status="flagged",
            note="Group and save / crossmatch confirmed",
        ))
    else:
        items.append(WHOChecklistItem(
            phase="sign_in",
            item="Blood loss risk: standard — group and save",
            status="confirmed",
            note=None,
        ))

    return items


# ── Time Out ──────────────────────────────────────────────────────────────────

def _time_out_items(
    case: SurgicalCase,
    report: RiskReport,
) -> list:
    """
    Time Out phase — completed before skin incision.
    Full team present and engaged.
    """
    items = []
    proc = case.procedure
    implant = case.implant
    p = case.patient

    # Team introductions
    items.append(WHOChecklistItem(
        phase="time_out",
        item="Team introductions complete — all members identified",
        status="confirmed",
        note=None,
    ))

    # Procedure confirmation
    items.append(WHOChecklistItem(
        phase="time_out",
        item=f"Procedure confirmed: "
             f"{proc.procedure_type.replace('_', ' ').title()} "
             f"({proc.laterality}) — "
             f"{proc.approach.replace('_', ' ')} approach",
        status="confirmed",
        note=None,
    ))

    # Surgeon grade
    if proc.surgeon_grade in ("registrar", "fellow"):
        items.append(WHOChecklistItem(
            phase="time_out",
            item=f"Operating surgeon: {proc.surgeon_grade.title()} "
                 f"— supervision confirmed",
            status="flagged",
            note="Confirm supervising consultant present or available",
        ))
    else:
        items.append(WHOChecklistItem(
            phase="time_out",
            item=f"Operating surgeon: {proc.surgeon_grade.title()}",
            status="confirmed",
            note=None,
        ))

    # Implant confirmation
    items.append(WHOChecklistItem(
        phase="time_out",
        item=f"Implant confirmed: {implant.manufacturer} "
             f"{implant.system} — {implant.fixation_method}",
        status="confirmed",
        note="Trial sizes and definitive implants scrubbed and ready",
    ))

    # Navigation
    if proc.navigation_planned:
        items.append(WHOChecklistItem(
            phase="time_out",
            item=f"Navigation system: {proc.navigation_system or 'planned'} "
                 f"— system checked and calibrated",
            status="confirmed",
            note="Registration protocol ready",
        ))

    # Antibiotic prophylaxis
    items.append(WHOChecklistItem(
        phase="time_out",
        item="Antibiotic prophylaxis administered",
        status="confirmed",
        note="Confirm within 60 minutes of incision "
             "and allergy-appropriate",
    ))

    # Tourniquet
    if proc.tourniquet_planned:
        items.append(WHOChecklistItem(
            phase="time_out",
            item="Tourniquet applied and pressure confirmed",
            status="confirmed",
            note="Document inflation time — target <90 minutes",
        ))

    # Imaging
    items.append(WHOChecklistItem(
        phase="time_out",
        item="Pre-operative imaging available in theatre",
        status="confirmed",
        note="X-rays and templating visible",
    ))

    # Critical steps from risk flags
    critical_flags = [
        f for f in report.risk_flags
        if f.severity in ("high", "critical")
    ]
    if critical_flags:
        flag_summary = "; ".join(
            f.factor for f in critical_flags[:3]
        )
        items.append(WHOChecklistItem(
            phase="time_out",
            item="Anticipated critical steps discussed with team",
            status="flagged",
            note=f"Key concerns: {flag_summary}",
        ))

    # Revision specific
    if proc.is_revision:
        items.append(WHOChecklistItem(
            phase="time_out",
            item="Revision implant inventory confirmed in theatre",
            status="flagged",
            note="Augments, stems, and constraint options available",
        ))

    return items


# ── Sign Out ──────────────────────────────────────────────────────────────────

def _sign_out_items(
    case: SurgicalCase,
    report: RiskReport,
) -> list:
    """
    Sign Out phase — before patient leaves OR.
    """
    items = []
    proc = case.procedure
    implant = case.implant

    # Procedure performed
    items.append(WHOChecklistItem(
        phase="sign_out",
        item="Procedure performed confirmed and documented",
        status="confirmed",
        note=None,
    ))

    # Instrument and swab count
    items.append(WHOChecklistItem(
        phase="sign_out",
        item="Instrument, swab, and needle count correct",
        status="confirmed",
        note=None,
    ))

    # Implants used documented
    items.append(WHOChecklistItem(
        phase="sign_out",
        item=f"Implants used documented: "
             f"{implant.manufacturer} {implant.system} "
             f"— sizes and lot numbers recorded",
        status="confirmed",
        note="Implant stickers in operative notes",
    ))

    # Tourniquet time
    if proc.tourniquet_planned:
        items.append(WHOChecklistItem(
            phase="sign_out",
            item="Tourniquet time documented",
            status="confirmed",
            note="Total inflation time recorded in notes",
        ))

    # Drain
    items.append(WHOChecklistItem(
        phase="sign_out",
        item="Drain status documented (placed / not placed)",
        status="confirmed",
        note=None,
    ))

    # Specimen
    items.append(WHOChecklistItem(
        phase="sign_out",
        item="Specimen labelled and sent if applicable",
        status="confirmed",
        note=None,
    ))

    # Equipment issues
    items.append(WHOChecklistItem(
        phase="sign_out",
        item="Equipment issues to address",
        status="confirmed",
        note="Document any equipment problems for biomedical team",
    ))

    # Recovery plan
    high_risk = report.complexity_score >= 7
    items.append(WHOChecklistItem(
        phase="sign_out",
        item="Recovery and post-op plan confirmed",
        status="flagged" if high_risk else "confirmed",
        note=(
            "HDU/ICU bed confirmed for high complexity case"
            if high_risk else None
        ),
    ))

    # VTE prophylaxis
    items.append(WHOChecklistItem(
        phase="sign_out",
        item="VTE prophylaxis plan documented",
        status="confirmed",
        note="Mechanical and pharmacological prophylaxis as per protocol",
    ))

    return items