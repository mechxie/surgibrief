# SurgiBrief

Pre-Operative Intelligence Suite.
AI-powered surgical risk assessment and OR briefing generation
for orthopaedic joint replacement surgery.

Built as a health AI portfolio project demonstrating clinical
decision support design, rule-based AI architecture, LLM
integration, and responsible AI deployment in a safety-critical
surgical context.

---

## The Problem

Every elective orthopaedic procedure requires a pre-operative
risk assessment and a team briefing before the patient enters
the operating room. In current practice:

- Risk assessment is informal and inconsistent
- Junior surgeons receive little structured feedback on plan quality
- OR team briefings are often incomplete or rushed
- WHO Surgical Safety Checklist compliance is variable
- Missing information is identified too late — sometimes intraoperatively

The consequences are real. Incomplete pre-operative assessment
contributes to preventable complications, extended operative time,
and patient safety incidents.

SurgiBrief addresses this by providing a structured, evidence-based
risk assessment and a complete OR briefing document — automatically
generated from the surgical plan.

---

## The Solution

A three-stage AI pipeline:

1. Risk Scoring  — rule-based engine scores 15+ risk factors
                   across patient, procedure, and implant domains
2. AI Analysis   — DeepSeek-R1 generates clinical narrative,
                   anaesthetic considerations, and plan modifications
3. Briefing      — WHO checklist populated automatically,
                   complete OR briefing document generated

Output:
  - Complexity score 1-10 with evidence-based rationale
  - Structured risk report with flag-level recommendations
  - Complete WHO Surgical Safety Checklist
  - Downloadable OR briefing document (markdown + JSON)
  - Interactive Streamlit dashboard

Positioned as clinical decision support — not autonomous diagnosis.
Clinical judgment takes precedence at all times.

---

## Demo

Run the dashboard:

    streamlit run src/dashboard/app.py

Or run the full pipeline from command line:

    python run_full_pipeline.py

Dashboard opens at http://localhost:8501

---

## Results

Sample case: 72-year-old female, BMI 38, ASA III, type 2 diabetes,
on warfarin. Right total knee replacement, severe varus deformity
18 degrees, registrar operating without navigation.

    Complexity Score:    8/10 — HIGH
    Risk Flags:          6 identified
    Critical flags:      1 (anticoagulation management)
    High flags:          3 (BMI, ASA III, severe deformity)
    WHO items flagged:   5
    Pre-op actions:      3 required
    Intraoperative alerts: 2

Pipeline runtime: approximately 45 seconds on local DeepSeek-R1 7B.

---

## Architecture

    +-------------------------------------------------------------+
    |                      Input Layer                            |
    |                                                             |
    |  Patient demographics, ASA grade, comorbidities             |
    |  Procedure type, approach, surgeon grade                    |
    |  Deformity parameters (varus/valgus, FFD, bone loss)        |
    |  Implant selection (manufacturer, system, fixation)         |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                  Rule-Based Risk Engine                     |
    |                                                             |
    |  Deterministic, auditable, cannot hallucinate a score       |
    |  15+ risk factors across three domains:                     |
    |    Patient: BMI, ASA, diabetes, anticoagulation,            |
    |             osteoporosis, previous surgery, renal, cardiac  |
    |    Procedure: revision, bilateral, deformity severity,      |
    |               bone loss, surgeon grade vs complexity        |
    |    Implant: fixation vs bone quality mismatch               |
    |  Complexity score 1-10 with level classification            |
    |  Missing information detection                              |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                    LLM Analysis Layer                       |
    |                                                             |
    |  Model: DeepSeek-R1 7B via Ollama (local, free)             |
    |  Input: scored risk flags + full case context               |
    |  Output: narrative summary, anaesthetic considerations,     |
    |          plan modifications, pre-op actions,                |
    |          intraoperative alerts, post-op considerations      |
    |  Fallback: programmatic brief if LLM fails                  |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                   Briefing Generator                        |
    |                                                             |
    |  WHO checklist: rule-based population across three phases   |
    |    Sign In   / Time Out / Sign Out                          |
    |  Items classified: confirmed / flagged / missing            |
    |  Risk flags embedded in checklist automatically             |
    |  LLM generates team briefing narrative                      |
    |  Output: JSON + downloadable markdown document              |
    +----------------------------+--------------------------------+
                                 |
                                 v
    +-------------------------------------------------------------+
    |                       Dashboard                             |
    |                                                             |
    |  Page 1 - New Case:     Full case input form + live pipeline|
    |  Page 2 - Risk Report:  Gauge, flags, narrative, charts     |
    |  Page 3 - OR Briefing:  WHO checklist, team, download       |
    |  Page 4 - Case History: Browse, filter, reload cases        |
    +-------------------------------------------------------------+

---

## Key Design Decision — Rules Score, LLM Explains

The most important architectural decision in SurgiBrief is the
separation of scoring from explanation.

The rule-based engine determines the complexity score.
The LLM explains and contextualises the score in natural language.

This means:
  - The system cannot hallucinate a risk score
  - Every score is fully auditable and traceable
  - LLM errors affect communication, not clinical scoring
  - The system is defensible in a regulated context

This is the correct architecture for safety-critical clinical AI.

---

## Risk Factors Scored

Patient factors:
  BMI >35 / >40, ASA grade III / IV, type 1 / type 2 diabetes,
  active anticoagulation, osteoporosis, previous ipsilateral
  surgery, renal impairment, cardiac history, known allergies

Procedure factors:
  Revision surgery, bilateral simultaneous, varus >8 / >15 degrees,
  valgus >10 degrees, fixed flexion deformity >10 / >20 degrees,
  bone loss (mild / moderate / severe), registrar operating on
  complex deformity without navigation

Implant factors:
  Cementless fixation in osteoporotic bone, cementless in elderly
  high BMI, severe bone loss without revision inventory confirmed

---

## WHO Checklist Coverage

Sign In (before anaesthesia):
  Patient identity, consent, site marking, anaesthesia check,
  allergy status, anticoagulation management, airway risk,
  blood loss risk and transfusion plan

Time Out (before incision):
  Team introductions, procedure confirmation, surgeon grade
  and supervision, implant confirmation, navigation system,
  antibiotic prophylaxis, tourniquet, imaging availability,
  critical steps discussion, revision inventory

Sign Out (before patient leaves OR):
  Procedure documented, instrument count, implant documentation,
  tourniquet time, drain status, specimen, equipment issues,
  recovery plan, VTE prophylaxis

---

## Tech Stack

| Component       | Technology              | Reason                          |
|-----------------|-------------------------|---------------------------------|
| Language        | Python 3.11             | Core build language             |
| LLM local       | DeepSeek-R1 7B via Ollama | Free, local, reasoning model  |
| LLM API         | GPT-4o / Claude Sonnet  | Production quality alternative  |
| Risk engine     | Python rule-based       | Deterministic, auditable        |
| Dashboard       | Streamlit               | Fast, clean, demoable           |
| Charts          | Plotly                  | Interactive visualisation       |
| Config          | YAML                    | Provider switch without code    |
| Output          | JSON + Markdown         | Structured and shareable        |

---

## Project Structure

    surgibrief/
    |
    +-- README.md                      <- This file
    +-- MODEL_CARD.md                  <- Responsible AI documentation
    +-- CASE_STUDY.md                  <- Full project case study
    +-- run_full_pipeline.py           <- Run everything end to end
    +-- run_analysis.py                <- Run risk analysis only
    +-- run_briefing.py                <- Run briefing generation only
    +-- requirements.txt
    |
    +-- configs/
    |   +-- config.yaml                <- Model provider switch
    |
    +-- prompts/
    |   +-- risk_analysis_prompt.txt   <- LLM risk analysis prompt
    |   +-- briefing_prompt.txt        <- LLM briefing prompt
    |
    +-- src/
    |   +-- core/
    |   |   +-- model_client.py        <- Unified model interface
    |   |   +-- schemas.py             <- All data schemas
    |   |   +-- case_generator.py      <- Synthetic case generator
    |   +-- risk/
    |   |   +-- scoring_engine.py      <- Rule-based risk scoring
    |   |   +-- analyser.py            <- LLM risk analysis
    |   +-- briefing/
    |   |   +-- who_checklist.py       <- WHO checklist builder
    |   |   +-- generator.py           <- OR briefing generator
    |   +-- dashboard/
    |       +-- app.py                 <- Streamlit dashboard
    |
    +-- data/
    |   +-- cases/                     <- Surgical case JSON files
    |   +-- reports/                   <- Risk report JSON files
    |   +-- briefings/                 <- Briefing JSON + MD files
    |
    +-- docs/
        +-- interview_guide.md         <- Interview preparation

---

## Procedures and Implant Systems

Procedures:
  Total Knee Replacement (TKR)
  Total Hip Replacement (THR)
  Unicompartmental Knee Replacement (UKR)

Implant systems:
  Stryker     - Triathlon (TKR), Accolade II/Trident (THR),
                Triathlon PKR (UKR), Mako navigation
  Zimmer Biomet - Persona (TKR), Taperloc/Continuum (THR),
                  Oxford (UKR), Rosa navigation
  Smith+Nephew  - Journey II (TKR), Anthology/R3 (THR),
                  Journey UNI (UKR), NAVIO navigation

---

## Clinical and Ethical Considerations

Decision Support Only
SurgiBrief is a decision support tool. It does not replace
clinical judgment. The surgical team retains full responsibility
for all clinical decisions.

No Real Patient Data
All development and testing used synthetic patient data.
No real patient records were used at any stage.

Auditable Scoring
Every complexity score is fully traceable to specific risk
factors with evidence citations. No black box scoring.

Human Review Always Required
All outputs are reviewed by the clinical team before acting.
The system surfaces information — it does not make decisions.

Privacy Preserving
DeepSeek-R1 via Ollama runs entirely locally.
No patient data leaves the machine.

---

## Limitations

| Limitation              | Detail                                              |
|-------------------------|-----------------------------------------------------|
| Synthetic validation    | Scoring rules not yet validated on real case data   |
| Rule completeness       | Risk factor list is not exhaustive                  |
| LLM narrative quality   | DeepSeek-R1 7B adequate but not state of the art    |
| No outcome linkage      | Cannot yet correlate risk scores with outcomes      |
| Single procedure scope  | Multi-procedure cases not handled                   |
| No EHR integration      | Manual data entry required                          |
| Regulatory status       | Not assessed for MHRA SaMD classification           |

---

## Roadmap

If Given More Time:
  - Validate risk scoring rules against published outcome data
  - Add anaesthetic risk scoring (RCRI, ACS NSQIP)
  - Outcome tracking linked to risk scores
  - Voice input for faster case entry
  - PDF briefing output

If This Were a Real Product:
  - EHR integration (Epic, Cerner) for automatic data population
  - MHRA SaMD regulatory assessment
  - Clinical validation study with orthopaedic units
  - Consultant sign-off workflow integration
  - Audit trail for governance and medicolegal purposes

---

## Running the Project

Prerequisites:
  Python 3.11+
  Ollama installed (https://ollama.com)
  8GB+ RAM for DeepSeek-R1 7B

Setup:

    git clone https://github.com/yourusername/surgibrief
    cd surgibrief
    python -m venv venv
    venv\\Scripts\\activate
    pip install -r requirements.txt
    ollama pull deepseek-r1:7b

Generate synthetic cases and run full pipeline:

    python run_full_pipeline.py

Launch dashboard:

    streamlit run src/dashboard/app.py

---

## Related Documents

    MODEL_CARD.md  - Responsible AI documentation
    CASE_STUDY.md  - Full project case study

---

## Author

S Xie
Medtech founder · Surgical AI researcher · AI Product Leader
London, UK

---

## Licence

MIT Licence
