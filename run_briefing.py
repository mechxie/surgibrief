"""
SurgiBrief — Briefing Generator Entry Point
Generates OR briefings for all analysed cases.

Run from project root:
  python run_briefing.py
"""

import sys
import os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.core.model_client import load_config
from src.briefing.generator import run_briefing_pipeline

if __name__ == "__main__":
    config = load_config()
    briefings = run_briefing_pipeline(config)