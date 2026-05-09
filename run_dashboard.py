"""
SurgiBrief — Dashboard Entry Point
Run from project root:
  python run_dashboard.py
  or
  streamlit run src/dashboard/app.py
"""

import subprocess
import sys

if __name__ == "__main__":
    subprocess.run([
        sys.executable, "-m", "streamlit",
        "run", "src/dashboard/app.py"
    ])