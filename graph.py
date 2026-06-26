from langgraph.graph import StateGraph, START, END
from agents.state import AgentState
from agents.data_explorer import data_explorer_node
from agents.strategy_planner import strategy_planner_node
from agents.python_executor import python_executor_node
from agents.auditor import auditor_node
from agents.business_analyst import business_analyst_node


def route_after_audit(state: AgentState) -> str:
    """Conditional edge: retry with new strategy or proceed to business analysis."""
    if state.get("should_retry", False):
        return "strategy_planner"
    return "business_analyst"


def build_graph():
    builder = StateGraph(AgentState)

    # Nodes
    builder.add_node("data_explorer", data_explorer_node)
    builder.add_node("strategy_planner", strategy_planner_node)
    builder.add_node("python_executor", python_executor_node)
    builder.add_node("auditor", auditor_node)
    builder.add_node("business_analyst", business_analyst_node)

    # Linear edges
    builder.add_edge(START, "data_explorer")
    builder.add_edge("data_explorer", "strategy_planner")
    builder.add_edge("strategy_planner", "python_executor")
    builder.add_edge("python_executor", "auditor")
    builder.add_edge("business_analyst", END)

    # Cyclic edge: auditor -> strategy_planner (retry) OR business_analyst (accept)
    builder.add_conditional_edges(
        "auditor",
        route_after_audit,
        {
            "strategy_planner": "strategy_planner",
            "business_analyst": "business_analyst",
        },
    )

    return builder.compile()


if __name__ == "__main__":
    graph = build_graph()
    try:
        print(graph.get_graph().draw_ascii())
    except Exception:
        print("Graph built successfully. Nodes:", list(graph.nodes))
