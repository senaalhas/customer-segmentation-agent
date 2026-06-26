from typing import TypedDict, Optional, List, Dict, Any, Annotated
import operator


class AgentState(TypedDict):
    csv_path: str
    df_head: Optional[str]
    df_stats: Optional[str]
    df_info: Optional[str]
    missing_values: Optional[str]
    n_rows: Optional[int]
    n_cols: Optional[int]
    columns: Optional[List[str]]
    selected_features: Optional[List[str]]
    strategy: Optional[str]
    algorithm: Optional[str]
    parameters: Optional[Dict[str, Any]]
    generated_code: Optional[str]
    execution_output: Optional[str]
    chart_path: Optional[str]
    cluster_summary: Optional[str]
    n_clusters: Optional[int]
    silhouette_score: Optional[float]
    evaluation: Optional[str]
    # LLM-in-the-loop judge output (Requirement 3)
    judge_verdict: Optional[str]      # "ACCEPT" | "RETRY"
    judge_score: Optional[int]        # 1..5 quality from the LLM judge
    judge_reasoning: Optional[str]    # human-readable judge explanation
    business_summary: Optional[str]
    should_retry: bool
    retry_count: int
    max_retries: int
    status: str
    messages: Annotated[list, operator.add]
