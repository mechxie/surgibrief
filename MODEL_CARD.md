# Model Card — SurgiBrief

Following the Model Card framework (Mitchell et al., 2019)
adapted for a hybrid rule-based and LLM clinical decision
support system.

---

## Model Details

| Field | Detail |
|---|---|
| Model name | SurgiBrief v1.0 |
| Model type | Hybrid — rule-based scoring + LLM narrative generation |
| Base LLM | DeepSeek-R1 7B (via Ollama) |
| Task | Surgical risk scoring, clinical narrative generation, OR briefing |
| Domain | Orthopaedic joint replacement surgery |
| Version | 1.0 — prototype |
| Date | May 2026 |
| Author | S Xie |

---

## Intended Use

### Primary Use Case
Pre-operative risk assessment and OR team briefing generation
for elective orthopaedic joint replacement surgery.

### Intended Users
- Surgical registrars and fellows preparing cases
- Consultant surgeons reviewing trainee plans
- Theatre nurses preparing for complex cases
- Anaesthetists reviewing patient risk profiles
- Hospital governance and audit teams

### Out of Scope Uses
- Autonomous clinical decision making
- Emergency or trauma surgery
- Intraoperative real-time guidance
- Patient-facing clinical advice
- Regulatory submission evidence without expert review
- Any context where AI error could cause direct patient harm
  without human review

---

## Architecture and Model Roles

### Stage 1 — Rule-Based Risk Scoring
No LLM involved. Deterministic Python rules score risk factors
across patient, procedure, and implant domains.

Risk level: None — rules are transparent and auditable.
Every score is fully traceable to specific risk factors.

### Stage 2 — LLM Narrative Generation
DeepSeek-R1 7B generates clinical narrative, anaesthetic
considerations, plan modifications, and action items.

Risk level: Low-Medium. LLM errors affect the quality of
explanation, not the underlying risk score. A hallucinated
narrative does not change the score — it only affects how
the score is communicated.

### Stage 3 — WHO Checklist Population
No LLM involved. Rule-based population from case data and
risk report. Deterministic and auditable.

Risk level: None — checklist items are generated from
structured case data, not LLM inference.

---

## Key Safety Design Decision

Rules score. LLM explains.

The complexity score is determined entirely by the rule-based
engine. The LLM cannot increase or decrease the score.
This means:
- The system cannot hallucinate a risk score
- All scoring is auditable and defensible
- LLM failure degrades communication quality, not safety

This is the correct architecture for safety-critical clinical AI.

---

## Training and Evaluation Data

### Data Source
All development used fully synthetic patient data.
No real patient records were used at any stage.

### Synthetic Data
18 surgical cases generated across TKR, THR, and UKR
with controlled variation across routine, complex, and
high-risk case profiles.

### Validation Status
Risk scoring rules are based on published evidence including
NICE guidelines, ASA classification, and orthopaedic
complication literature. Formal validation against real
outcome data has not been performed.

---

## Performance

### Risk Scoring
Rule-based scoring is deterministic — same inputs always
produce the same score. No probabilistic uncertainty.

### LLM Narrative Quality
DeepSeek-R1 7B produces clinically adequate narratives for
most cases. Quality degrades on highly complex multi-factor
cases where context length approaches model limits.

GPT-4o and Claude Sonnet produce noticeably richer narratives
and are recommended for production deployment.

### Known Limitations
- Risk factor list is not exhaustive
- Scoring weights are not empirically validated
- LLM narrative quality varies with case complexity
- No outcome data linkage to validate score predictive value

---

## Ethical Considerations

### Patient Safety
All outputs are decision support only. Clinical team retains
full responsibility. System surfaces information — it does
not make decisions.

### Transparency
Every risk flag includes the evidence basis for the flag
and a specific recommendation. No black box outputs.

### Privacy
Default deployment uses DeepSeek-R1 via Ollama — fully local,
no data leaves the machine. API alternatives require
appropriate data governance before use with real patient data.

### Bias
Scoring rules are based on published evidence which may
reflect existing biases in orthopaedic research populations.
Performance across different patient demographics, surgical
settings, and healthcare systems has not been evaluated.

### Regulatory Status
Not assessed for MHRA Software as a Medical Device (SaMD)
classification. A formal regulatory assessment would be
required before deployment in a clinical setting.

---

## Recommendations for Production Use

1. Clinical validation — validate risk scoring rules against
   real outcome data from a representative orthopaedic cohort
2. Expert review — all generated briefings reviewed by
   consultant surgeon before use in clinical practice
3. Governance framework — define escalation pathway for
   critical risk flags and missing information items
4. Regulatory assessment — MHRA SaMD determination required
5. EHR integration — replace manual data entry with
   automated population from existing clinical systems
6. Audit trail — log all generated reports for governance
   and medicolegal purposes

---
