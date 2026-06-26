import json
from langchain_core.tools import tool
from langchain_core.messages import HumanMessage, SystemMessage
from .state import AgentState
from .llm import get_llm, llm_invoke


@tool
def select_clustering_strategy(
    algorithm: str,
    n_clusters: int,
    reasoning: str,
    linkage: str = "ward",
    eps: float = 0.5,
    min_samples: int = 5,
) -> str:
    """Select the clustering algorithm and parameters based on data analysis.

    Args:
        algorithm: One of: KMeans, DBSCAN, AgglomerativeClustering, GaussianMixture
        n_clusters: Expected number of clusters (ignored by DBSCAN)
        reasoning: Brief explanation of why this algorithm fits the data
        linkage: Linkage criterion for AgglomerativeClustering (ward, complete, average)
        eps: Neighborhood radius for DBSCAN
        min_samples: Core point threshold for DBSCAN
    """
    return json.dumps({
        "algorithm": algorithm,
        "n_clusters": n_clusters,
        "reasoning": reasoning,
        "linkage": linkage,
        "eps": eps,
        "min_samples": min_samples,
    })


SYSTEM_MSG = """You are a data science strategist. Analyze the dataset statistics and
choose the best clustering algorithm. You MUST call the select_clustering_strategy tool
with your decision. Be concise in your reasoning."""


def strategy_planner_node(state: AgentState) -> dict:
    llm = get_llm(temperature=0.2)
    llm_with_tools = llm.bind_tools([select_clustering_strategy])

    retry_info = ""
    if state.get("retry_count", 0) > 0:
        prev_params = json.dumps(state.get("parameters", {}))
        judge_feedback = state.get("judge_reasoning") or ""
        retry_info = (
            f"\n\nRETRY #{state['retry_count']} — previous attempt was REJECTED by the Auditor.\n"
            f"Previous: algorithm={state.get('algorithm')}, "
            f"silhouette={state.get('silhouette_score')}, "
            f"params={prev_params}\n"
            f"Auditor feedback:\n{judge_feedback}\n"
            f"You MUST address the Auditor's feedback: try a DIFFERENT algorithm or "
            f"significantly different parameters than before."
        )

    user_msg = (
        f"Dataset: {state['n_rows']} rows, {state['n_cols']} columns\n"
        f"Columns: {state['columns']}\n"
        f"Selected features: {state['selected_features']}\n"
        f"Descriptive statistics:\n{state['df_stats']}"
        f"{retry_info}"
    )

    response = llm_invoke(llm_with_tools, [
        SystemMessage(content=SYSTEM_MSG),
        HumanMessage(content=user_msg),
    ])

    strategy = _parse_tool_call(response)

    return {
        "strategy": strategy["reasoning"],
        "algorithm": strategy["algorithm"],
        "parameters": strategy["parameters"],
        "status": "strategy_planned",
        "messages": [
            f"[Strategy Planner] Strategy: {strategy['reasoning']}",
            f"[Strategy Planner] Algorithm: {strategy['algorithm']} | Params: {strategy['parameters']}",
        ],
    }


def _parse_tool_call(response) -> dict:
    if response.tool_calls:
        args = response.tool_calls[0]["args"]
    else:
        args = json.loads(response.content)

    algorithm = args.get("algorithm", "KMeans")
    n_clusters = args.get("n_clusters", 5)

    if algorithm == "KMeans":
        parameters = {"n_clusters": n_clusters, "random_state": 42, "n_init": 10}
    elif algorithm == "DBSCAN":
        parameters = {"eps": args.get("eps", 0.5), "min_samples": args.get("min_samples", 5)}
    elif algorithm == "AgglomerativeClustering":
        parameters = {"n_clusters": n_clusters, "linkage": args.get("linkage", "ward")}
    elif algorithm == "GaussianMixture":
        parameters = {"n_components": n_clusters, "random_state": 42}
    else:
        parameters = {"n_clusters": n_clusters, "random_state": 42, "n_init": 10}

    return {
        "algorithm": algorithm,
        "parameters": parameters,
        "reasoning": args.get("reasoning", ""),
    }
