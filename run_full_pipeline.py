"""
SurgiBrief — Full Pipeline Entry Point
Runs all three stages end to end:
  1. Generate synthetic cases
  2. Score and analyse risk
  3. Generate OR briefings

Run from project root:
  python run_full_pipeline.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.model_client import load_config
from src.core.case_generator import generate_all_cases
from src.risk.analyser import run_analysis_pipeline
from src.briefing.generator import run_briefing_pipeline

if __name__ == "__main__":
    config = load_config()

    print("\nSurgiBrief — Full Pipeline")
    print("=" * 40)

    print("\n[1/3] Generating synthetic cases...")
    cases = generate_all_cases(config)

    print("\n[2/3] Running risk analysis...")
    reports = run_analysis_pipeline(config)

    print("\n[3/3] Generating OR briefings...")
    briefings = run_briefing_pipeline(config)

    print(f"\nComplete.")
    print(f"  Cases:     {len(cases)}")
    print(f"  Reports:   {len(reports)}")
    print(f"  Briefings: {len(briefings)}")
    print(f"\nView briefings in: data/briefings/")