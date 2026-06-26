"""Evaluation framework (Requirement 3 — "demonstrating the effectiveness of the agent").

Runs the full multi-agent pipeline headlessly over every dataset in `data/` and
records, for each one, what the LLM-in-the-loop Auditor decided (ACCEPT/RETRY),
the silhouette score, the judge quality score, and how many retries were used.
It then computes an aggregate acceptance rate and asks the LLM to write a short
meta-evaluation of whether the agent succeeded overall.

Usage:
    python evaluate.py
"""
import os
import sys
import time
import glob
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from graph import build_graph
from agents.llm import get_llm, llm_invoke
from langchain_core.messages import HumanMessage, SystemMessage

DATA_DIR = Path(__file__).parent / "data"
MAX_RETRIES = 3
REPORT_PATH = Path(__file__).parent / "evaluation_report.md"


def _initial_state(csv_path: str) -> dict:
    return {
        "csv_path": csv_path,
        "df_head": None, "df_stats": None, "df_info": None, "missing_values": None,
        "n_rows": None, "n_cols": None, "columns": None, "selected_features": None,
        "strategy": None, "algorithm": None, "parameters": None,
        "generated_code": None, "execution_output": None,
        "chart_path": None, "cluster_summary": None,
        "n_clusters": None, "silhouette_score": None, "evaluation": None,
        "judge_verdict": None, "judge_score": None, "judge_reasoning": None,
        "business_summary": None,
        "should_retry": False, "retry_count": 0, "max_retries": MAX_RETRIES,
        "status": "initialized", "messages": [],
    }


def run_one(graph, csv_path: str) -> dict:
    """Run the pipeline on one dataset; return a result record (never raises)."""
    name = Path(csv_path).stem
    t0 = time.time()
    record = {
        "dataset": name, "status": "ERROR", "algorithm": None,
        "n_clusters": None, "silhouette": None, "judge_verdict": None,
        "judge_score": None, "retries": 0, "elapsed_s": 0.0, "error": None,
    }
    try:
        final = graph.invoke(
            _initial_state(str(csv_path)),
            {"recursion_limit": 6 + MAX_RETRIES * 3},
        )
        record.update({
            "status": final.get("status", "?"),
            "algorithm": final.get("algorithm"),
            "n_clusters": final.get("n_clusters"),
            "silhouette": final.get("silhouette_score"),
            "judge_verdict": final.get("judge_verdict"),
            "judge_score": final.get("judge_score"),
            "retries": final.get("retry_count", 0),
            "elapsed_s": round(time.time() - t0, 1),
        })
    except Exception as e:
        record["error"] = f"{type(e).__name__}: {e}"
        record["elapsed_s"] = round(time.time() - t0, 1)
    return record


def meta_evaluate(records: list) -> str:
    """LLM meta-evaluation: did the agent succeed overall? (Requirement 3)."""
    rows = "\n".join(
        f"- {r['dataset']}: status={r['status']}, algo={r['algorithm']}, "
        f"clusters={r['n_clusters']}, silhouette={r['silhouette']}, "
        f"judge={r['judge_verdict']}({r['judge_score']}/5), retries={r['retries']}"
        for r in records
    )
    prompt = (
        "You are evaluating an autonomous customer-segmentation agent. Below is the "
        "outcome of running it on several datasets. Write a concise (4-6 sentence) "
        "verdict on whether the AGENT is effective: does it pick sensible algorithms, "
        "self-correct via its LLM judge, and produce acceptable segmentations? Note any "
        "dataset where it clearly failed.\n\n" + rows
    )
    try:
        llm = get_llm(temperature=0.2)
        resp = llm_invoke(llm, [SystemMessage(content="You are an ML evaluation expert."),
                                HumanMessage(content=prompt)])
        return resp.content
    except Exception as e:
        return f"(LLM meta-evaluation unavailable: {e})"


def write_report(records, meta, acceptance_rate, avg_sil, avg_score):
    lines = ["# Evaluation Report — Autonomous Customer Segmentation Agent", ""]
    lines.append(f"- Datasets evaluated: **{len(records)}**")
    lines.append(f"- Acceptance rate (LLM judge = ACCEPT): **{acceptance_rate:.0%}**")
    lines.append(f"- Mean silhouette: **{avg_sil:.4f}**")
    lines.append(f"- Mean judge quality: **{avg_score:.2f} / 5**")
    lines.append("")
    lines.append("## Per-dataset results")
    lines.append("")
    lines.append("| Dataset | Status | Algorithm | Clusters | Silhouette | Judge | Score | Retries |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for r in records:
        lines.append(
            f"| {r['dataset']} | {r['status']} | {r['algorithm']} | "
            f"{r['n_clusters']} | {r['silhouette']} | {r['judge_verdict']} | "
            f"{r['judge_score']}/5 | {r['retries']} |"
        )
        if r.get("error"):
            lines.append(f"  - error: {r['error']}")
    lines.append("")
    lines.append("## LLM meta-evaluation (effectiveness of the agent)")
    lines.append("")
    lines.append(meta)
    lines.append("")
    REPORT_PATH.write_text("\n".join(lines), encoding="utf-8")


def main():
    csvs = sorted(glob.glob(str(DATA_DIR / "*.csv")))
    if not csvs:
        print(f"No CSV datasets found in {DATA_DIR}")
        sys.exit(1)

    print(f"Evaluating agent on {len(csvs)} datasets (max_retries={MAX_RETRIES})...\n")
    graph = build_graph()

    records = []
    for csv_path in csvs:
        print(f"  -> {Path(csv_path).name} ...", end=" ", flush=True)
        rec = run_one(graph, csv_path)
        records.append(rec)
        print(f"{rec['judge_verdict'] or rec['status']} | "
              f"sil={rec['silhouette']} | {rec['elapsed_s']}s"
              + (f"  ERROR: {rec['error']}" if rec['error'] else ""))

    accepted = sum(1 for r in records if r["judge_verdict"] == "ACCEPT")
    valid = [r for r in records if isinstance(r["silhouette"], (int, float))]
    acceptance_rate = accepted / len(records) if records else 0.0
    avg_sil = sum(r["silhouette"] for r in valid) / len(valid) if valid else 0.0
    scored = [r for r in records if isinstance(r["judge_score"], (int, float))]
    avg_score = sum(r["judge_score"] for r in scored) / len(scored) if scored else 0.0

    print("\n--- Summary ---")
    print(f"Acceptance rate: {acceptance_rate:.0%} ({accepted}/{len(records)})")
    print(f"Mean silhouette: {avg_sil:.4f}")
    print(f"Mean judge score: {avg_score:.2f}/5")

    print("\nAsking the LLM for a meta-evaluation...")
    meta = meta_evaluate(records)
    print("\n" + meta)

    write_report(records, meta, acceptance_rate, avg_sil, avg_score)
    print(f"\nReport written to {REPORT_PATH}")


if __name__ == "__main__":
    main()
