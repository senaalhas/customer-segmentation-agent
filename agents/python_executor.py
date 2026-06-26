"""Python Executor agent.

Requirement 2 (tool usage): this node is driven by an LLM "Coder" that writes a
clustering script and runs it through the `run_python_code` tool. The labels the
script produces are read back, and the quality metrics + chart are recomputed
in-process so the reported numbers are always trustworthy regardless of what the
generated code printed.

If the LLM-generated code fails to run or to produce valid labels, we fall back
to a deterministic sklearn routine so the pipeline never stalls.
"""
import os
import re
import json

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score
from langchain_core.messages import HumanMessage, SystemMessage

from .state import AgentState
from .llm import get_llm, llm_invoke
from .tools import run_python_code


CODER_SYSTEM = """You are the Python Coder inside an automated customer-segmentation pipeline.
Write a COMPLETE, self-contained Python script that clusters the dataset, evaluates the
result, and prints it. Then call the `run_python_code` tool to execute it.

Script requirements:
- import pandas as pd, numpy as np, and what you need from sklearn / matplotlib.
- Read the CSV from os.environ['CSV_PATH'].
- Use ONLY these columns as features (in this order): {features}
- Apply {algorithm} with parameters {params}.
- Standardize the features with StandardScaler before clustering.
- Compute the silhouette score (for DBSCAN, ignore the -1 noise label).
- Save a scatter chart (feature[0] vs feature[1], coloured by cluster) to os.environ['CHART_PATH'].
- Save the cluster labels (one int per CSV row, in row order) to os.environ['LABELS_PATH']
  using np.savetxt(path, labels, fmt='%d').
- End with EXACTLY:  print(json.dumps({{"n_clusters": <int>, "silhouette": <float>}}))

Do not call input(). Do not call plt.show(). Keep it short and correct."""


def python_executor_node(state: AgentState) -> dict:
    csv_path = state["csv_path"]
    features = state["selected_features"]
    algorithm = state["algorithm"]
    params = state.get("parameters", {})

    df = pd.read_csv(csv_path)
    X = df[features].values
    X_scaled = StandardScaler().fit_transform(X)

    # --- Try the LLM-driven, tool-based path first (Requirement 2) ---
    llm_out = _llm_driven_labels(algorithm, params, features, csv_path)
    if llm_out is not None:
        labels, code, stdout, via = llm_out
    else:
        labels = _deterministic_labels(algorithm, params, X_scaled)
        code, stdout, via = "", "(deterministic fallback: LLM code path failed)", "fallback"

    n_clusters = len(set(labels)) - (1 if -1 in labels else 0)

    # Trustworthy metric + chart recomputed in-process from the actual labels.
    valid = labels != -1
    if n_clusters >= 2 and valid.sum() > n_clusters:
        score = float(silhouette_score(X_scaled[valid], labels[valid]))
    else:
        score = -1.0

    output_dir = os.path.dirname(csv_path) or "."
    chart_path = os.path.join(output_dir, "cluster_chart.png")
    _create_chart(X, labels, features, algorithm, n_clusters, score, chart_path)

    summary = _build_summary(df, features, labels)

    code_log = (
        f"# Algorithm: {algorithm}({params}) on {features} | executed via: {via}\n"
        f"# Result: {n_clusters} clusters, silhouette={score:.4f}\n"
        f"# --- Code generated & executed by the LLM Coder via run_python_code ---\n{code}\n"
    )

    return {
        "generated_code": code_log,
        "execution_output": stdout,
        "chart_path": chart_path,
        "n_clusters": n_clusters,
        "silhouette_score": round(score, 4),
        "cluster_summary": summary,
        "status": "executed",
        "messages": [
            f"[Executor] Clustering executed via Python tool ({via})",
            f"[Executor] {n_clusters} clusters | Silhouette: {score:.4f}",
        ],
    }


# ---------------------------------------------------------------------------
# LLM-driven path: an agent writes code and runs it through run_python_code
# ---------------------------------------------------------------------------
def _llm_driven_labels(algorithm, params, features, csv_path):
    """Return (labels, code, stdout, via) or None on any failure."""
    output_dir = os.path.dirname(csv_path) or "."
    labels_path = os.path.join(output_dir, "_labels_tmp.txt")
    chart_path = os.path.join(output_dir, "cluster_chart.png")

    # The tool runs in a subprocess that inherits the current env, so we expose
    # the paths to the generated script through environment variables.
    os.environ["CSV_PATH"] = csv_path
    os.environ["CHART_PATH"] = chart_path
    os.environ["LABELS_PATH"] = labels_path
    os.environ["MPLBACKEND"] = "Agg"  # headless matplotlib in the subprocess
    for p in (labels_path,):
        if os.path.exists(p):
            os.remove(p)

    try:
        llm = get_llm(temperature=0.0)
        llm_with_tools = llm.bind_tools([run_python_code])
        system = CODER_SYSTEM.format(
            features=features,
            algorithm=algorithm,
            params=json.dumps(params),
        )
        response = llm_invoke(llm_with_tools, [
            SystemMessage(content=system),
            HumanMessage(content="Write the script now and execute it with run_python_code."),
        ])
        code = _extract_code(response)
        if not code:
            return None

        stdout = run_python_code.invoke({"code": code})

        labels = _read_labels(labels_path)
        if labels is None or len(labels) == 0:
            return None
        return labels, code, stdout, "llm_tool"
    except Exception:
        return None
    finally:
        try:
            os.remove(labels_path)
        except OSError:
            pass


def _extract_code(response) -> str:
    """Pull the code argument out of a run_python_code tool call, or a code block."""
    if getattr(response, "tool_calls", None):
        for call in response.tool_calls:
            if call.get("name") == "run_python_code":
                return call["args"].get("code", "")
    content = getattr(response, "content", "") or ""
    fence = re.search(r"```(?:python)?\s*(.*?)```", content, re.DOTALL)
    return fence.group(1) if fence else content.strip()


def _read_labels(path):
    try:
        return np.loadtxt(path).astype(int).ravel()
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Deterministic fallback (used only if the LLM code path fails)
# ---------------------------------------------------------------------------
def _deterministic_labels(algorithm, params, X_scaled):
    if algorithm == "KMeans":
        model = KMeans(**params)
    elif algorithm == "DBSCAN":
        model = DBSCAN(**params)
    elif algorithm == "AgglomerativeClustering":
        model = AgglomerativeClustering(**params)
    elif algorithm == "GaussianMixture":
        model = GaussianMixture(**params)
    else:
        model = KMeans(n_clusters=5, random_state=42, n_init=10)
    return model.fit_predict(X_scaled)


def _create_chart(X, labels, features, algorithm, n_clusters, score, chart_path):
    fig, ax = plt.subplots(figsize=(12, 8))
    fig.patch.set_facecolor('#F8FAFC')
    ax.set_facecolor('#FFFFFF')

    unique_labels = sorted(set(labels))
    palette = ['#3B82F6', '#10B981', '#F59E0B', '#EF4444', '#8B5CF6',
               '#EC4899', '#14B8A6', '#F97316', '#6366F1', '#84CC16']

    for i, label in enumerate(unique_labels):
        mask = labels == label
        label_name = f"Cluster {label}" if label != -1 else "Noise"
        color = '#CBD5E1' if label == -1 else palette[i % len(palette)]
        ax.scatter(
            X[mask, 0], X[mask, 1],
            c=[color], label=label_name,
            alpha=0.75, s=70, edgecolors='white', linewidth=0.8,
        )

    ax.set_xlabel(features[0], fontsize=12, color='#334155', fontweight=500)
    ax.set_ylabel(features[1], fontsize=12, color='#334155', fontweight=500)
    ax.set_title(f"{algorithm}  —  {n_clusters} clusters  |  Silhouette: {score:.3f}",
                 fontsize=15, fontweight=700, color='#0F172A', pad=16)
    ax.legend(loc='best', fontsize=10, framealpha=0.9, edgecolor='#E2E8F0')
    ax.grid(True, alpha=0.15, color='#94A3B8')
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.spines['left'].set_color('#E2E8F0')
    ax.spines['bottom'].set_color('#E2E8F0')
    plt.tight_layout()
    plt.savefig(chart_path, dpi=150, bbox_inches='tight', facecolor='#F8FAFC')
    plt.close()


def _build_summary(df, features, labels):
    df = df.copy()
    df['Cluster'] = labels
    lines = []
    for col in features:
        lines.append(f"--- {col} by Cluster ---")
        lines.append(df.groupby('Cluster')[col].agg(['mean', 'std', 'count']).round(2).to_string())
        lines.append("")
    lines.append("Cluster sizes:")
    lines.append(df['Cluster'].value_counts().sort_index().to_string())
    return "\n".join(lines)
