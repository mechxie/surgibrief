"""
SurgiBrief
src/core/case_generator.py

Generates synthetic surgical cases for development
and testing. No real patient data used.

Produces cases across a spectrum of complexity:
  - Routine: low risk, straightforward
  - Complex: multiple moderate risk factors
  - High risk: multiple high/critical risk factors

Each case includes ground truth complexity classification
for evaluation purposes.

Author: S Xie
"""

import json
import random
import yaml
from pathlib import Path
from datetime import datetime
from dataclasses import asdict
from rich.console import Console
from rich.progress import track
from src.core.schemas import (
    PatientProfile,
    ProcedureDetails,
    DeformityParameters,
    ImplantPlan,
    SurgicalCase,
)

console = Console()


# ── Config ────────────────────────────────────────────────────────────────────

def load_config(path: str = "configs/config.yaml") -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


# ── Procedure Configurations ──────────────────────────────────────────────────

PROCEDURE_CONFIGS = {
    "total_knee_replacement": {
        "full_name": "Total Knee Replacement",
        "prefix": "TKR",
        "approaches": [
            "medial_parapatellar",
            "subvastus",
            "midvastus",
        ],
        "bearing_types": [
            "cruciate_retaining",
            "posterior_stabilised",
        ],
        "has_patella": True,
        "has_alignment": True,
    },
    "total_hip_replacement": {
        "full_name": "Total Hip Replacement",
        "prefix": "THR",
        "approaches": [
            "posterior",
            "direct_anterior",
            "anterolateral",
            "direct_lateral",
        ],
        "bearing_types": [
            "ceramic_on_xlpe",
            "ceramic_on_ceramic",
            "metal_on_xlpe",
        ],
        "has_patella": False,
        "has_alignment": False,
    },
    "unicompartmental_knee_replacement": {
        "full_name": "Unicompartmental Knee Replacement",
        "prefix": "UKR",
        "approaches": [
            "minimally_invasive_medial",
            "minimally_invasive_lateral",
        ],
        "bearing_types": [
            "fixed_bearing",
            "mobile_bearing",
        ],
        "has_patella": False,
        "has_alignment": True,
    },
}

IMPLANT_SYSTEMS = {
    "Stryker": {
        "total_knee_replacement": "Triathlon",
        "total_hip_replacement": "Accolade II / Trident",
        "unicompartmental_knee_replacement": "Triathlon PKR",
        "navigation": "Stryker Mako",
    },
    "Zimmer Biomet": {
        "total_knee_replacement": "Persona",
        "total_hip_replacement": "Taperloc / Continuum",
        "unicompartmental_knee_replacement": "Oxford Partial Knee",
        "navigation": "Zimmer Rosa",
    },
    "Smith+Nephew": {
        "total_knee_replacement": "Journey II",
        "total_hip_replacement": "Anthology / R3",
        "unicompartmental_knee_replacement": "Journey UNI",
        "navigation": "Smith+Nephew NAVIO",
    },
}

ANTICOAGULANTS = [
    "warfarin",
    "rivaroxaban",
    "apixaban",
    "dabigatran",
    "clopidogrel",
]

ALLERGIES = [
    "penicillin",
    "latex",
    "iodine",
    "aspirin",
    "sulfonamides",
    "nickel",
]


# ── Case Style Profiles ───────────────────────────────────────────────────────
# Controls the probability of risk factors for each case style

CASE_PROFILES = {
    "routine": {
        "age_range": (55, 72),
        "bmi_range": (22.0, 30.0),
        "asa_range": (1, 2),
        "diabetes_prob": 0.05,
        "hypertension_prob": 0.15,
        "anticoagulation_prob": 0.05,
        "osteoporosis_prob": 0.05,
        "previous_surgery_prob": 0.05,
        "smoker_prob": 0.10,
        "renal_prob": 0.03,
        "cardiac_prob": 0.05,
        "varus_valgus_range": (-5.0, 8.0),
        "ffd_range": (0.0, 8.0),
        "lld_range": (0.0, 5.0),
        "bone_loss_prob": 0.05,
        "revision_prob": 0.0,
        "bilateral_prob": 0.0,
        "navigation_prob": 0.3,
        "cementless_prob": 0.4,
    },
    "complex": {
        "age_range": (68, 80),
        "bmi_range": (28.0, 38.0),
        "asa_range": (2, 3),
        "diabetes_prob": 0.35,
        "hypertension_prob": 0.50,
        "anticoagulation_prob": 0.30,
        "osteoporosis_prob": 0.25,
        "previous_surgery_prob": 0.25,
        "smoker_prob": 0.20,
        "renal_prob": 0.15,
        "cardiac_prob": 0.20,
        "varus_valgus_range": (-12.0, 18.0),
        "ffd_range": (5.0, 20.0),
        "lld_range": (5.0, 15.0),
        "bone_loss_prob": 0.30,
        "revision_prob": 0.10,
        "bilateral_prob": 0.10,
        "navigation_prob": 0.5,
        "cementless_prob": 0.2,
    },
    "high_risk": {
        "age_range": (75, 90),
        "bmi_range": (35.0, 48.0),
        "asa_range": (3, 4),
        "diabetes_prob": 0.65,
        "hypertension_prob": 0.80,
        "anticoagulation_prob": 0.60,
        "osteoporosis_prob": 0.55,
        "previous_surgery_prob": 0.45,
        "smoker_prob": 0.30,
        "renal_prob": 0.35,
        "cardiac_prob": 0.50,
        "varus_valgus_range": (-18.0, 25.0),
        "ffd_range": (15.0, 35.0),
        "lld_range": (10.0, 25.0),
        "bone_loss_prob": 0.60,
        "revision_prob": 0.35,
        "bilateral_prob": 0.15,
        "navigation_prob": 0.6,
        "cementless_prob": 0.1,
    },
}


# ── Individual Field Generators ───────────────────────────────────────────────

def _generate_patient(
    profile: dict,
    case_style: str,
) -> PatientProfile:
    """Generates a patient profile from a case style profile."""
    age = random.randint(*profile["age_range"])
    bmi = round(random.uniform(*profile["bmi_range"]), 1)
    asa = random.randint(*profile["asa_range"])

    diabetes = random.random() < profile["diabetes_prob"]
    diabetes_type = (
        random.choice(["type_1", "type_2"])
        if diabetes else None
    )

    anticoagulation = random.random() < profile["anticoagulation_prob"]
    anticoagulation_agent = (
        random.choice(ANTICOAGULANTS)
        if anticoagulation else None
    )

    previous_surgery = (
        random.random() < profile["previous_surgery_prob"]
    )
    previous_surgery_detail = (
        random.choice([
            "previous arthroscopy",
            "previous osteotomy",
            "previous internal fixation",
            "previous unicompartmental replacement",
        ])
        if previous_surgery else None
    )

    # Allergies — 20% chance of having one
    allergies = (
        [random.choice(ALLERGIES)]
        if random.random() < 0.20 else []
    )

    return PatientProfile(
        age=age,
        sex=random.choice(["male", "female"]),
        bmi=bmi,
        asa_grade=asa,
        diabetes=diabetes,
        diabetes_type=diabetes_type,
        hypertension=random.random() < profile["hypertension_prob"],
        anticoagulation=anticoagulation,
        anticoagulation_agent=anticoagulation_agent,
        osteoporosis=random.random() < profile["osteoporosis_prob"],
        previous_ipsilateral_surgery=previous_surgery,
        previous_surgery_detail=previous_surgery_detail,
        smoker=random.random() < profile["smoker_prob"],
        renal_impairment=random.random() < profile["renal_prob"],
        cardiac_history=random.random() < profile["cardiac_prob"],
        known_allergies=allergies,
    )


def _generate_procedure(
    procedure_key: str,
    profile: dict,
    manufacturer: str,
) -> ProcedureDetails:
    """Generates procedure details from a case style profile."""
    proc_config = PROCEDURE_CONFIGS[procedure_key]
    is_revision = random.random() < profile["revision_prob"]
    is_bilateral = random.random() < profile["bilateral_prob"]

    use_navigation = random.random() < profile["navigation_prob"]
    nav_system = (
        IMPLANT_SYSTEMS[manufacturer]["navigation"]
        if use_navigation else None
    )

    return ProcedureDetails(
        procedure_type=procedure_key,
        laterality=(
            "bilateral" if is_bilateral
            else random.choice(["right", "left"])
        ),
        approach=random.choice(proc_config["approaches"]),
        surgeon_grade=random.choice([
            "consultant", "registrar", "fellow"
        ]),
        hospital_setting=random.choice([
            "teaching", "district_general", "private"
        ]),
        anaesthesia_planned=random.choice([
            "spinal", "general", "combined_spinal_epidural"
        ]),
        tourniquet_planned=(
            procedure_key != "total_hip_replacement"
        ),
        navigation_planned=use_navigation,
        navigation_system=nav_system,
        is_revision=is_revision,
        revision_reason=(
            random.choice([
                "aseptic loosening",
                "periprosthetic joint infection",
                "instability",
                "periprosthetic fracture",
            ])
            if is_revision else None
        ),
    )


def _generate_deformity(profile: dict) -> DeformityParameters:
    """Generates deformity parameters from a case style profile."""
    vv = round(random.uniform(*profile["varus_valgus_range"]), 1)
    ffd = round(random.uniform(*profile["ffd_range"]), 1)
    lld = round(random.uniform(*profile["lld_range"]), 1)

    bone_loss = random.random() < profile["bone_loss_prob"]
    bone_loss_location = (
        random.choice([
            "medial tibial plateau",
            "lateral tibial plateau",
            "medial femoral condyle",
            "acetabulum",
            "proximal femur",
        ])
        if bone_loss else None
    )
    bone_loss_grade = (
        random.choice(["mild", "moderate", "severe"])
        if bone_loss else None
    )

    return DeformityParameters(
        varus_valgus_degrees=vv,
        fixed_flexion_deformity=ffd,
        leg_length_discrepancy_mm=lld,
        bone_loss_present=bone_loss,
        bone_loss_location=bone_loss_location,
        bone_loss_grade=bone_loss_grade,
    )


def _generate_implant(
    procedure_key: str,
    manufacturer: str,
    profile: dict,
) -> ImplantPlan:
    """Generates implant plan from procedure and profile."""
    proc_config = PROCEDURE_CONFIGS[procedure_key]
    implant_info = IMPLANT_SYSTEMS[manufacturer]

    use_cementless = random.random() < profile["cementless_prob"]
    fixation = "cementless" if use_cementless else "cemented"

    alignment = None
    if proc_config["has_alignment"]:
        alignment = random.choice([
            "mechanical_alignment",
            "kinematic_alignment",
            "restricted_kinematic_alignment",
        ])

    patella = None
    if proc_config["has_patella"]:
        patella = random.random() < 0.5

    return ImplantPlan(
        manufacturer=manufacturer,
        system=implant_info[procedure_key],
        fixation_method=fixation,
        bearing_type=random.choice(proc_config["bearing_types"]),
        patella_resurfacing_planned=patella,
        alignment_technique=alignment,
        custom_implant=False,
        trial_sizes_available=True,
    )


# ── Main Case Generator ───────────────────────────────────────────────────────

def generate_single_case(
    procedure_key: str,
    case_style: str,
    case_id: str,
) -> SurgicalCase:
    """
    Generates a single synthetic surgical case.

    Args:
        procedure_key: total_knee_replacement etc.
        case_style:    routine / complex / high_risk
        case_id:       unique identifier

    Returns:
        SurgicalCase dataclass
    """
    profile = CASE_PROFILES[case_style]
    manufacturer = random.choice([
        "Stryker", "Zimmer Biomet", "Smith+Nephew"
    ])

    patient = _generate_patient(profile, case_style)
    procedure = _generate_procedure(
        procedure_key, profile, manufacturer
    )
    deformity = _generate_deformity(profile)
    implant = _generate_implant(
        procedure_key, manufacturer, profile
    )

    return SurgicalCase(
        case_id=case_id,
        patient=patient,
        procedure=procedure,
        deformity=deformity,
        implant=implant,
        case_style=case_style,
        created_at=datetime.now().isoformat(),
    )


def generate_all_cases(config: dict) -> list:
    """
    Generates the full synthetic case dataset.

    Distribution per procedure:
      - 40% routine
      - 40% complex
      - 20% high_risk

    Returns list of SurgicalCase objects and
    saves each to data/cases/ as JSON.
    """
    output_dir = Path(config["paths"]["cases"])
    output_dir.mkdir(parents=True, exist_ok=True)

    procedures = config["generation"]["procedures"]
    num_cases = config["generation"]["num_cases"]
    cases_per_procedure = num_cases // len(procedures)

    style_pool = (
        ["routine"] * 4 +
        ["complex"] * 4 +
        ["high_risk"] * 2
    )

    prefix_map = {
        "total_knee_replacement": "TKR",
        "total_hip_replacement": "THR",
        "unicompartmental_knee_replacement": "UKR",
    }

    all_cases = []

    console.print(
        "\n[bold green]" + "=" * 55 + "[/bold green]"
    )
    console.print(
        "[bold green] SurgiBrief — Synthetic Case Generator[/bold green]"
    )
    console.print(
        "[bold green]" + "=" * 55 + "[/bold green]\n"
    )

    for procedure_key in procedures:
        proc_name = PROCEDURE_CONFIGS[procedure_key]["full_name"]
        prefix = prefix_map[procedure_key]

        console.print(
            f"[bold yellow]Generating: {proc_name}[/bold yellow]"
        )

        styles = style_pool.copy()
        random.shuffle(styles)

        for i in track(
            range(cases_per_procedure),
            description=f"  {proc_name[:40]}...",
        ):
            case_id = f"{prefix}-{i+1:03d}"
            style = styles[i % len(styles)]

            case = generate_single_case(
                procedure_key=procedure_key,
                case_style=style,
                case_id=case_id,
            )

            # Save to file
            case_file = output_dir / f"{case_id}.json"
            with open(case_file, "w", encoding="utf-8") as f:
                json.dump(case.to_dict(), f, indent=2)

            all_cases.append(case)

    _print_summary(all_cases)
    return all_cases


def _print_summary(cases: list) -> None:
    """Prints dataset summary."""
    styles = [c.case_style for c in cases]
    revisions = sum(1 for c in cases if c.procedure.is_revision)
    high_bmi = sum(1 for c in cases if c.patient.bmi > 35)
    high_asa = sum(1 for c in cases if c.patient.asa_grade >= 3)
    nav_planned = sum(
        1 for c in cases if c.procedure.navigation_planned
    )

    console.print(
        f"\n[bold green]{'=' * 55}[/bold green]"
    )
    console.print(
        "[bold green] Generation Complete[/bold green]"
    )
    console.print(
        f"[bold green]{'=' * 55}[/bold green]\n"
    )
    console.print(f"  Total cases:        {len(cases)}")
    console.print(f"  Routine:            {styles.count('routine')}")
    console.print(f"  Complex:            {styles.count('complex')}")
    console.print(f"  High risk:          {styles.count('high_risk')}")
    console.print(f"  Revision cases:     {revisions}")
    console.print(f"  BMI > 35:           {high_bmi}")
    console.print(f"  ASA grade ≥ 3:      {high_asa}")
    console.print(f"  Navigation planned: {nav_planned}")
    console.print(f"\n  Cases saved to: data/cases/\n")


# ── Entry Point ───────────────────────────────────────────────────────────────

if __name__ == "__main__":
    config = load_config()
    cases = generate_all_cases(config)