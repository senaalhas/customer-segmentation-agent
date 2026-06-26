"""Auditor agent — the LLM-in-the-loop evaluation (Requirement 3).

Instead of a hard threshold on the silhouette score, the Auditor feeds the
clustering evidence (silhouette, cluster count, per-cluster profiles, sizes) to
an LLM judge that decides whether the segmentation SUCCEEDED and therefore
whether the pipeline should ACCEPT or RETRY with a different strategy. This LLM
in the loop is what "checks if the first system succeeded".

It also drives the autonomous decision loop (Requirement 1): the judge's
verdict, combined with the retry budget, decides the next graph node.
"""
import json

from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage

from .state import AgentState
from .llm import get_llm, llm_invoke


@tool
def judge_clustering(
    verdict: str,
    quality_score: int,
    reasoning: str,
    suggested_change: str,
) -> str:
    """Judge whether the clustering result is a successful, meaningful segmentation.

    Args:
        verdict: "ACCEPT" if the segmentation is good enough to deliver to the
            business, otherwise "RETRY".
        quality_score: Overall quality from 1 (useless) to 5 (excellent).
        reasoning: Short justification grounded in the metrics and profiles.
        suggested_change: If RETRY, concretely what to change next
            (algorithm / number of clusters / parameters / features).
    """
    return json.dumps({
        "verdict": verdict,
        "quality_score": quality_score,
        "reasoning": reasoning,
        "suggested_change": suggested_change,
    })


JUDGE_SYSTEM = """You are the QA Auditor of an automated customer-segmentation pipeline.
Your job is to decide whether the clustering result that was just produced is a
SUCCESSFUL, meaningful segmentation, or whether the system should RETRY with a
different strategy.

Weigh ALL of the evidence:
- Silhouette score (range -1..1): <0.20 weak, 0.20-0.40 borderline, >0.40 good,
  >0.55 strong.
- Number of clusters: 2..8 is typical; a single effective cluster is a failure.
- Cluster balance: one giant cluster plus noise/many tiny clusters is usually bad.
- Profile distinctness: do the per-feature means clearly separate the groups?

Return verdict "ACCEPT" only when the clusters are distinct and business-usable.
Otherwise return "RETRY" and state precisely what to change. Be strict but fair:
do NOT accept noise-dominated, degenerate, or trivially-split results."""


def auditor_node(state: AgentState) -> dict:
    score = state.get("silhouette_score", -1.0)
    n_clusters = state.get("n_clusters", 0)
    retry_count = state.get("retry_count", 0)
    max_retries = state.get("max_retries", 3)
    cluster_summary = state.get("cluster_summary", "n/a")
    algorithm = state.get("algorithm", "?")
    params = state.get("parameters", {})

    # Hard guardrail: a degenerate result cannot be judged, force a retry.
    if n_clusters < 2:
        return _result(
            evaluation=f"INVALID — only {n_clusters} cluster(s) found. Need >= 2.",
            should_retry=retry_count < max_retries,
            verdict="RETRY", quality=1,
            suggested="Switch algorithm or change parameters to get >= 2 clusters.",
            note=f" Forcing retry ({retry_count + 1}/{max_retries}).",
            retry_count=retry_count, max_retries=max_retries,
            judge_source="guardrail",
        )

    # ---- LLM-in-the-loop evaluation (Requirement 3) ----
    user_msg = (
        f"Evidence about the clustering result you must judge:\n"
        f"- Algorithm: {algorithm} with parameters {json.dumps(params)}\n"
        f"- Clusters found: {n_clusters}\n"
        f"- Silhouette score: {score:.4f}\n"
        f"- Retry attempt: {retry_count}/{max_retries}\n\n"
        f"Cluster profiles (per-feature mean / std / count, then sizes):\n"
        f"{cluster_summary}\n\n"
        f"Call the judge_clustering tool with your verdict."
    )

    try:
        llm = get_llm(temperature=0.0)
        response = llm_invoke(
            llm.bind_tools([judge_clustering]),
            [SystemMessage(content=JUDGE_SYSTEM), HumanMessage(content=user_msg)],
        )
        j = _parse(response)
        judge_source = "llm_judge"
    except Exception as e:
        # If the judge LLM is unavailable, fall back to a metric rule so the
        # pipeline never stalls. The normal path still uses the LLM judge.
        j = _metric_fallback(score, retry_count, max_retries, str(e))
        judge_source = "metric_fallback"

    verdict = j["verdict"].upper().strip()
    quality = int(j.get("quality_score", 3))
    reasoning = j.get("reasoning", "")
    suggested = j.get("suggested_change", "")

    should_retry = (verdict == "RETRY") and (retry_count < max_retries)
    note = ""
    if verdict == "RETRY" and retry_count >= max_retries:
        note = " Max retries reached — accepting best result so far."

    evaluation = (
        f"LLM JUDGE → {verdict}  (quality {quality}/5)\n"
        f"Reasoning: {reasoning}\n"
        f"Silhouette: {score:.4f} | Clusters: {n_clusters}{note}"
    )
    return _result(
        evaluation=evaluation,
        should_retry=should_retry,
        verdict=verdict, quality=quality,
        suggested=suggested, note=note,
        retry_count=retry_count, max_retries=max_retries,
        judge_source=judge_source,
    )


def _result(evaluation, should_retry, verdict, quality, suggested, note,
            retry_count, max_retries, judge_source):
    new_retry_count = retry_count + 1 if should_retry else retry_count
    decision = "RETRY -> Strategy Planner" if should_retry else "ACCEPTED"
    return {
        "evaluation": evaluation,
        "should_retry": should_retry,
        "retry_count": new_retry_count,
        "judge_verdict": verdict,
        "judge_score": quality,
        "judge_reasoning": evaluation,
        "status": "retrying" if should_retry else "completed",
        "messages": [
            f"[Auditor] ({judge_source}) {evaluation}",
            f"[Auditor] Decision: {decision}"
            + (f" | Suggested next: {suggested}" if should_retry and suggested else ""),
        ],
    }


def _parse(response) -> dict:
    if getattr(response, "tool_calls", None):
        args = response.tool_calls[0]["args"]
    else:
        args = json.loads(response.content)
    return {
        "verdict": str(args.get("verdict", "RETRY")).upper(),
        "quality_score": args.get("quality_score", 3),
        "reasoning": args.get("reasoning", ""),
        "suggested_change": args.get("suggested_change", ""),
    }


def _metric_fallback(score, retry_count, max_retries, err):
    accept = score >= 0.30 or retry_count >= max_retries
    return {
        "verdict": "ACCEPT" if accept else "RETRY",
        "quality_score": 3,
        "reasoning": f"Judge LLM unavailable ({err}); used silhouette rule (>=0.30 accept).",
        "suggested_change": "Try a different algorithm or number of clusters.",
    }
