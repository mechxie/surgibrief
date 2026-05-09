# Case Study — SurgiBrief

Author: S Xie
Date: May 2026
Read time: 8 minutes

---

## The Problem I Set Out to Solve

I have spent six years building surgical AI systems. In that
time I have observed something consistent across surgical
training programmes and hospital quality teams:

Pre-operative assessment is informal. Team briefings are
inconsistent. WHO checklist compliance is variable. And the
gap between a surgeon's plan and the team's shared understanding
of that plan is often wider than anyone acknowledges.

The consequences are not abstract. Incomplete pre-operative
risk assessment contributes to preventable complications.
Missing information identified intraoperatively wastes time
and increases risk. Inconsistent team briefings mean the
scrub nurse, anaesthetist, and surgeon are not always working
from the same picture.

I built SurgiBrief to address this. Not as a research project.
As a product — with a clear user, a clear workflow, and a
clear output.

---

## Why I Was Qualified to Build This

I built the surgical planning algorithm for my company from
concept to working Python code. I developed backend components
for a surgical navigation system. I understand orthopaedic
workflows, implant systems, deformity correction, and the
clinical decisions that happen in the operating room.

This means I could design the risk scoring rules with genuine
clinical credibility. I know what a varus deformity of 18
degrees means intraoperatively. I know why cementless fixation
in osteoporotic bone is a problem. I know what a registrar
operating on a complex case without navigation looks like from
a governance perspective.

That domain depth is not decorative. It is what makes the
product clinically defensible.

---

## Key Product Decisions

### Decision 1 — Rules Score, LLM Explains

The most important architectural decision in SurgiBrief.

I deliberately separated the risk scoring logic from the LLM
layer. The rule-based engine determines the complexity score.
The LLM explains and contextualises it in natural language.

Why this matters: in a safety-critical clinical context, a
hallucinated risk score is a patient safety issue. A hallucinated
explanation of a correctly calculated score is a communication
quality issue. These are very different failure modes with very
different consequences.

By keeping scoring deterministic and auditable, I ensured that
LLM failure degrades output quality, not clinical safety.

This is the architecture I would defend in a regulatory review.
It is also the architecture I would explain in an interview as
evidence of responsible AI product thinking.

### Decision 2 — WHO Checklist as a First-Class Output

Most pre-operative tools treat the WHO Surgical Safety Checklist
as an afterthought — a paper form someone fills in separately.

I made it a first-class output of the pipeline. The checklist
is populated automatically from the case data and risk report.
Risk flags are embedded directly into the relevant checklist
items. Missing information appears as flagged items requiring
resolution before surgery proceeds.

This means the briefing document and the safety checklist are
the same document — not two separate workflows.

### Decision 3 — DeepSeek-R1 as the Local LLM

I chose DeepSeek-R1 7B over Llama 3.1 for this project
deliberately. DeepSeek-R1 is a reasoning model — it uses
chain-of-thought reasoning before producing output. This makes
it better suited to multi-factor risk analysis where the model
needs to reason across several clinical variables simultaneously.

The thinking tags (the chain-of-thought output wrapped in
<think>...</think>) are stripped automatically before the
response reaches the pipeline. This is a clean engineering
solution to a model-specific behaviour.

### Decision 4 — Synthetic Cases with Ground Truth Complexity

I generated 18 synthetic surgical cases across three procedure
types and three complexity profiles (routine, complex, high risk).
Each case was generated with known ground truth characteristics
that allow informal evaluation of whether the risk scoring
engine produces clinically appropriate scores.

This is the same ground-truth-first design principle I used
in the Surgical Report Intelligence Assistant. Define what
correct looks like before you build the system that produces it.

### Decision 5 — Missing Information as a Safety Feature

The pipeline explicitly identifies missing information in the
surgical plan — fields that are absent but clinically important.
These appear as flagged items in the WHO checklist and as
pre-op action items in the briefing.

This is a product design decision. A tool that silently ignores
missing information is dangerous in a clinical context. A tool
that surfaces missing information and requires it to be resolved
before surgery is a safety tool.

---

## What I Built

A three-stage Python pipeline with a Streamlit dashboard.

Stage 1 — Rule-Based Risk Engine
Scores 15+ risk factors across patient, procedure, and implant
domains. Produces a complexity score 1-10 with level
classification (low/moderate/high/critical) and a list of
structured risk flags each with severity, score contribution,
recommendation, and evidence basis.

Stage 2 — LLM Analysis Layer
DeepSeek-R1 7B takes the scored risk flags and full case
context and generates a clinical narrative, anaesthetic
considerations, plan modifications, pre-op actions,
intraoperative alerts, and post-op considerations.
Fallback programmatic brief if LLM fails.

Stage 3 — OR Briefing Generator
WHO Surgical Safety Checklist populated automatically across
all three phases. Risk flags embedded in relevant checklist
items. LLM generates team briefing narrative. Output is
structured JSON and downloadable markdown document.

Dashboard
Four-page Streamlit dashboard: case input form with live
pipeline execution, risk report with complexity gauge and
flag cards, OR briefing with WHO checklist and download,
case history with filters and charts.

---

## Results

Sample high-risk case:
72-year-old female, BMI 38, ASA III, type 2 diabetes,
warfarin anticoagulation, right TKR, severe varus 18 degrees,
registrar operating without navigation.

    Complexity score:     8/10 — HIGH
    Risk flags:           6
    Critical flags:       1
    High flags:           3
    WHO items flagged:    5
    Pre-op actions:       3
    Pipeline runtime:     ~45 seconds (DeepSeek-R1 7B local)

The system correctly identified anticoagulation management
as the critical flag, flagged the registrar-complexity mismatch,
and recommended navigation or consultant supervision for the
severe deformity case.

---

## How This Connects to the Portfolio

SurgiBrief is the third project in a portfolio that covers
the full surgical intelligence lifecycle:

SurgiBrief (Project 3)
  Before surgery — risk assessment and team briefing

Surgical Report Intelligence Assistant (Project 1)
  After surgery — operative report extraction and audit

MedEvidence (Project 2)
  Evidence base — clinical literature synthesis

Together they demonstrate AI product thinking across the
complete surgical workflow. No other candidate in the
interview pool has built this.

---

## What I Would Do Next

If I had more time:
  - Validate risk scoring rules against published outcome data
  - Add RCRI and ACS NSQIP anaesthetic risk scoring
  - Outcome tracking to correlate risk scores with complications
  - Voice input for faster case entry in clinical settings

If this were a real product:
  - EHR integration for automatic data population
  - MHRA SaMD regulatory assessment
  - Clinical validation study with orthopaedic units
  - Consultant sign-off workflow integration
  - Audit trail for governance and medicolegal purposes

---

## What This Project Taught Me

Two things stand out.

First, the architecture decision that matters most in clinical
AI is not which model to use. It is where to put the model in
the pipeline. Putting the LLM in the explanation layer rather
than the scoring layer was the most important decision I made.
It is also the decision I am most confident defending in a
regulatory or clinical governance context.

Second, the WHO Surgical Safety Checklist is a product design
problem, not a compliance problem. Most implementations treat
it as a form to fill in. The right implementation treats it
as a structured communication tool that surfaces the most
important information at the most important moment. Building
it as a first-class pipeline output rather than a separate
workflow was the right product decision.

---

Full code available at:
github.com/yourusername/surgibrief