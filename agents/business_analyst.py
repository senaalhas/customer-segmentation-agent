from langchain_core.messages import HumanMessage, SystemMessage
from .state import AgentState
from .llm import get_llm, llm_invoke

BUSINESS_SUMMARY_PROMPT = """As a business analyst, explain the customer segmentation results to a business owner in a clear, non-technical, and business-oriented language. Avoid technical jargon.

You MUST write the entire response in English. Under no circumstances should you write in Turkish or any other language.

Available Data:
- Total number of customers: {n_rows}
- Selected features: {selected_features}
- Selected algorithm: {algorithm}
- Found number of clusters: {n_clusters}
- Quality score (silhouette score): {silhouette_score} (range -1 to 1, higher is better)
- Cluster details:
{cluster_summary}

Please respond in the following format:

## 📊 Business Summary
[Provide a brief, 2-3 sentence high-level assessment in language a business owner can understand in 10 seconds.]

## 👥 Customer Segments
[For each cluster, give it a business-friendly name and a short explanation. For example:]
- **Segment 0: "Mid-Class Regular Shoppers"** — Average income is X, spending habit is Y. [What do you recommend for this group?]

## 💡 Strategic Recommendations
[List 3-4 concrete, actionable business recommendations for the business owner.]

## ⚠️ Key Considerations & Risks
[List any potential risks or warnings. If none, write "No significant risks detected."]
"""

QA_SYSTEM_PROMPT = """You are a customer segmentation consultant. A business owner is asking questions about the segmentation results. Based on the data below, provide clear, simple, and business-focused answers in English. Avoid technical jargon. Give concrete examples and rounded numbers.

You MUST write the entire response in English. Under no circumstances should you write in Turkish or any other language.

Segmentation data:
- Total customers: {n_rows}
- Features: {selected_features}
- Algorithm: {algorithm}
- Number of clusters: {n_clusters}
- Cluster details:
{cluster_summary}

Rules:
- Do not make up anything. Answer strictly based on the provided data.
- Help the business owner make decisions.
- Round numbers and present them in a clear, easy-to-read format.
"""


def business_analyst_node(state: AgentState) -> dict:
    llm = get_llm(temperature=0.4)
    prompt = BUSINESS_SUMMARY_PROMPT.format(
        n_rows=state.get("n_rows", "?"),
        selected_features=state.get("selected_features", "?"),
        algorithm=state.get("algorithm", "?"),
        n_clusters=state.get("n_clusters", "?"),
        silhouette_score=state.get("silhouette_score", "?"),
        cluster_summary=state.get("cluster_summary", "No data available"),
    )
    response = llm_invoke(llm, [HumanMessage(content=prompt)])

    return {
        "business_summary": response.content,
        "status": "completed",
        "messages": [
            "[Business Analyst] Business-oriented summary generated",
        ],
    }


def ask_question(state: dict, question: str) -> str:
    system_prompt = QA_SYSTEM_PROMPT.format(
        n_rows=state.get("n_rows", "?"),
        selected_features=state.get("selected_features", "?"),
        algorithm=state.get("algorithm", "?"),
        n_clusters=state.get("n_clusters", "?"),
        cluster_summary=state.get("cluster_summary", "No data available"),
    )

    llm = get_llm(temperature=0.3)
    response = llm_invoke(llm, [
        SystemMessage(content=system_prompt),
        HumanMessage(content=question),
    ])
    return response.content
