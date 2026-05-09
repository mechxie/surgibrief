"""
SurgiBrief — Risk Analysis Entry Point
Runs scoring and LLM analysis on all cases.

Run from project root:
  python run_analysis.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.model_client import load_config
from src.risk.analyser import run_analysis_pipeline

if __name__ == "__main__":
    config = load_config()
    reports = run_analysis_pipeline(config)