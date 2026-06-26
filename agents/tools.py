"""Agent tools.

This module supplies the *tool-usage capability* (Requirement 2). The headline
tool is `run_python_code`: it lets an LLM agent write a Python snippet and
actually execute it in an isolated subprocess, then read the output back.

The LLM "Coder" agent (see `python_executor.py`) uses this tool to generate and
run its own clustering code, instead of relying on a fixed, hard-coded routine.
"""
import os
import sys
import subprocess
import tempfile

from langchain_core.tools import tool


@tool
def run_python_code(code: str) -> str:
    """Execute a Python snippet in a subprocess and return its output.

    Use this to run the clustering code you write. Inside the script you may use
    `pandas as pd`, `numpy as np`, `sklearn`, and `matplotlib` (Agg backend).
    The runtime injects these environment variables:
      - os.environ['CSV_PATH']    : path to the customer CSV to read
      - os.environ['CHART_PATH']  : path where you must save the scatter chart
      - os.environ['LABELS_PATH'] : path where you must save cluster labels
                                     (one integer per CSV row, in row order)

    Contract for the script: read the CSV, cluster it, compute the silhouette
    score, save the chart and the labels, then print EXACTLY one JSON line:
        print(json.dumps({"n_clusters": <int>, "silhouette": <float>}))
    Do not call input() and do not call plt.show().
    """
    with tempfile.NamedTemporaryFile(
        "w", suffix=".py", delete=False, encoding="utf-8"
    ) as f:
        f.write(code)
        script_path = f.name

    try:
        proc = subprocess.run(
            [sys.executable, script_path],
            capture_output=True,
            text=True,
            timeout=90,
        )
        return (
            f"EXIT: {proc.returncode}\n"
            f"STDOUT:\n{proc.stdout}\n"
            f"STDERR:\n{proc.stderr}"
        )
    except subprocess.TimeoutExpired:
        return "EXIT: TIMEOUT\nSTDOUT:\n\nSTDERR:\nExecution exceeded 90s."
    finally:
        try:
            os.unlink(script_path)
        except OSError:
            pass
