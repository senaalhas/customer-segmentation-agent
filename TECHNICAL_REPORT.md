# Technical Report: Agentic Customer Segmentation System

**Project Title:** Autonomous Multi-Agent Customer Segmentation Platform
**Date:** May 2026
**Version:** 1.0

---

## 1. Introduction

### 1.1 Problem Statement

Customer segmentation is a fundamental practice in retail and e-commerce that divides a customer base into distinct groups based on shared characteristics such as purchasing behavior, demographic profiles, and spending patterns. Traditional segmentation approaches require significant manual effort: a data scientist must explore the dataset, select appropriate features, choose a clustering algorithm, tune its hyperparameters, evaluate the result quality, and finally translate the technical findings into actionable business insights. This workflow is time-consuming, requires deep domain expertise, and is difficult to replicate across different datasets or business contexts.

### 1.2 Proposed Solution

This project proposes an **autonomous multi-agent system** that automates the entire customer segmentation pipeline. Rather than a single monolithic script, the system employs a team of specialized AI agents — each responsible for a distinct phase of the analysis — coordinated through a stateful graph-based workflow. A large language model (LLM) powers the strategic decision-making agents, enabling the system to reason about dataset characteristics and select appropriate analytical approaches dynamically.

The system is designed to accept a raw customer dataset (CSV format) and produce a complete segmentation result including: selected features, chosen algorithm with parameters, cluster assignments, quality metrics, scatter plot visualizations, and a business-oriented summary report written in natural language.

### 1.3 Objectives

- Design and implement a multi-agent pipeline for autonomous customer segmentation
- Enable intelligent algorithm selection based on dataset characteristics
- Provide built-in quality assessment with automatic retry capability
- Deliver results through an interactive web-based dashboard
- Support multiple clustering algorithms (KMeans, DBSCAN, Hierarchical, Gaussian Mixture)

---

## 2. System Architecture

### 2.1 Overview

The system follows a **multi-agent orchestration pattern** built on top of a directed graph workflow. Each node in the graph represents a specialized agent with a well-defined responsibility. Data flows through the graph sequentially, with conditional edges enabling iterative refinement when quality thresholds are not met.

```
┌─────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   Data       │────▶│   Strategy        │────▶│   Python          │
│   Explorer   │     │   Planner         │     │   Executor        │
│              │     │                   │     │                   │
└─────────────┘     └──────────────────┘     └──────────────────┘
                                                      │
                                                      ▼
┌─────────────┐     ┌──────────────────┐     ┌──────────────────┐
│   Business   │◀────│   Auditor         │◀────│   (Clusters)      │
│   Analyst    │     │                   │     │                   │
└─────────────┘     └────────┬─────────┘     └──────────────────┘
                             │
                             │ Score < Threshold
                             ▼
                    ┌──────────────────┐
                    │   Retry (loop     │
                    │   back to         │
                    │   Strategy        │
                    │   Planner)        │
                    └──────────────────┘
```

### 2.2 Agent Descriptions

| Agent | Role | Input | Output |
|---|---|---|---|
| **Data Explorer** | Loads the dataset, inspects schema, handles missing values, identifies and selects the most relevant features for clustering | Raw CSV file path | Cleaned data, selected features, data statistics |
| **Strategy Planner** | Analyzes dataset characteristics (size, dimensionality, feature types) and recommends the most suitable clustering algorithm and hyperparameters | Feature statistics, dataset metadata | Algorithm name, parameter dictionary, reasoning |
| **Python Executor** | Executes the chosen clustering algorithm on the selected features, computes silhouette score, generates scatter plot visualization | Algorithm, parameters, feature matrix | Cluster labels, silhouette score, chart image path |
| **Auditor** | Evaluates the quality of clustering results using the silhouette score threshold; decides whether to accept or request a retry with a different strategy | Silhouette score, cluster count, labels | Accept/reject decision, evaluation text |
| **Business Analyst** | Translates the technical clustering results into a plain-language business report describing each customer segment and providing strategic recommendations | Cluster summary, feature statistics, algorithm info | Business summary in natural language |

### 2.3 Conditional Workflow

The graph contains a **conditional edge** after the Auditor node:

- If the silhouette score meets or exceeds the acceptance threshold (>= 0.4), the workflow proceeds to the Business Analyst.
- If the score is below the threshold and the retry counter has not been exhausted, the workflow loops back to the Strategy Planner, which must propose a different algorithm or parameter set.
- If retries are exhausted, the workflow proceeds with the best result obtained so far and the Business Analyst notes the quality limitation in its report.

---

## 3. Technology Stack

### 3.1 Core Framework

| Component | Technology | Purpose |
|---|---|---|
| **Agent Orchestration** | LangGraph (>= 0.2.0) | Stateful multi-agent workflow as a directed graph with conditional edges |
| **LLM Integration** | LangChain Core (>= 0.3.0) | Unified interface for invoking LLMs with structured prompts and tool calling |
| **LLM Provider** | To be determined | A commercial LLM API will be used to power the Strategy Planner and Business Analyst agents. The specific model and provider have not yet been finalized — candidates include Anthropic Claude, Google Gemini, and OpenAI GPT families. The integration layer is designed to be provider-agnostic through LangChain's abstract interface. |
| **Data Processing** | Pandas (>= 2.0.0), NumPy (>= 1.24.0) | Data loading, cleaning, feature engineering, statistical operations |
| **Machine Learning** | Scikit-learn (>= 1.3.0) | Clustering algorithms (KMeans, DBSCAN, AgglomerativeClustering, GaussianMixture), silhouette scoring, data scaling |
| **Visualization** | Matplotlib (>= 3.7.0), Seaborn (>= 0.12.0) | Scatter plots, cluster visualization, chart styling |
| **Web Interface** | Streamlit (>= 1.30.0) | Interactive dashboard for uploading data, running the pipeline, and viewing results |
| **Image Handling** | Pillow (>= 10.0.0) | Image processing for chart embedding |

### 3.2 Development Environment

- **Language:** Python 3.10+
- **Package Management:** pip with requirements.txt
- **Environment Variables:** `.env` file for API keys (not committed to version control)
- **Operating System:** Windows 11 / cross-platform compatible

### 3.3 Project Structure

```
senaproje/
├── app.py                    # Streamlit web application (entry point)
├── graph.py                  # LangGraph workflow definition
├── requirements.txt          # Python dependencies
├── .env                      # API keys (gitignored)
├── generate_test_data.py     # Synthetic data generator for testing
├── agents/
│   ├── __init__.py
│   ├── state.py              # Shared state schema (TypedDict)
│   ├── llm.py                # LLM client configuration
│   ├── data_explorer.py      # Data Explorer agent node
│   ├── strategy_planner.py   # Strategy Planner agent node
│   ├── python_executor.py    # Python Executor agent node
│   ├── auditor.py            # Auditor agent node
│   └── business_analyst.py   # Business Analyst agent node
└── data/
    └── Mall_Customers.csv    # Sample dataset
```

---

## 4. Datasets

### 4.1 Primary Dataset: Mall Customer Segmentation

- **Source:** [Kaggle — Customer Segmentation Tutorial in Python](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
- **Size:** 200 records, 5 columns
- **Format:** CSV
- **Fields:** CustomerID, Gender, Age, Annual Income (k$), Spending Score (1-100)
- **Suitability:** This dataset is the primary candidate for development and testing. It is small, clean, well-documented, and contains exactly the type of features (numerical spending and income metrics) that clustering algorithms handle effectively. The dataset is widely used in the machine learning community for segmentation tutorials, making it ideal for benchmarking and validating the system's algorithm selection logic.

### 4.2 Secondary Dataset: Online Retail (UCI)

- **Source:** [UCI Machine Learning Repository — Online Retail](https://archive.ics.uci.edu/dataset/352/online+retail)
- **Size:** ~541,909 transactions, 8 columns
- **Format:** CSV
- **Fields:** InvoiceNo, StockCode, Description, Quantity, InvoiceDate, UnitPrice, CustomerID, Country
- **Suitability:** This is a real-world transactional dataset from a UK-based online retailer spanning December 2010 to December 2011. It requires significant preprocessing (aggregating transactions per customer, computing RFM — Recency, Frequency, Monetary — features) before clustering can be applied. This dataset will be used to test the system's ability to handle larger, noisier data and to validate the Data Explorer agent's feature engineering capabilities.

### 4.3 Tertiary Dataset: E-commerce Customer Behavior

- **Source:** [Kaggle — E-commerce Customer Behavior Dataset](https://www.kaggle.com/datasets/uom190346a/e-commerce-customer-behavior-dataset)
- **Size:** ~2,000–5,000 records (varies by version)
- **Format:** CSV
- **Fields:** Customer ID, Gender, Age, City, Membership Tier, Total Spend, Items Purchased, Average Rating, Discount Utilized, etc.
- **Suitability:** This dataset captures richer customer behavior including membership tiers, discount usage, and satisfaction ratings. It provides an opportunity to test the system with higher-dimensional feature spaces and mixed feature types, evaluating whether the Strategy Planner agent can reason about feature relevance and dimensionality reduction.

### 4.4 Custom Dataset Generation

In addition to publicly available datasets, a synthetic data generator (`generate_test_data.py`) will be implemented to produce controlled test datasets with known cluster structures. This enables:

- **Unit testing** of individual agents with predictable inputs
- **Edge case testing** with varying numbers of clusters, outliers, and feature distributions
- **Performance benchmarking** across different dataset sizes and dimensionalities

### 4.5 Dataset Selection Criteria

The datasets were selected based on the following criteria:

| Criterion | Weight | Rationale |
|---|---|---|
| Relevance to customer segmentation | High | Must contain customer-level behavioral or demographic features |
| Feature richness | Medium | Should include both numerical and categorical fields |
| Data quality | High | Minimal missing values and well-documented schema |
| Public availability | High | Must be freely accessible for academic use |
| Size diversity | Medium | Ranging from small (200 rows) to medium (~500K rows) to test scalability |

---

## 5. Implementation Plan

### 5.1 Phase 1: Foundation (Week 1)

1. Set up project structure and Python virtual environment
2. Define the shared state schema (`agents/state.py`) using TypedDict with annotated message accumulation
3. Implement the Data Explorer agent:
   - CSV loading and schema inspection
   - Missing value detection and reporting
   - Automatic feature selection based on data types and variance
4. Implement the Python Executor agent:
   - KMeans, DBSCAN, AgglomerativeClustering, GaussianMixture wrappers
   - StandardScaler normalization
   - Silhouette score computation
   - Matplotlib scatter plot generation with professional styling

### 5.2 Phase 2: LLM Integration (Week 2)

5. Configure LLM client module (`agents/llm.py`) with provider-agnostic interface
6. Implement the Strategy Planner agent:
   - System prompt engineering for algorithm recommendation
   - Tool calling interface for structured algorithm/parameter output
   - Dataset analysis and reasoning pipeline
7. Implement the Auditor agent:
   - Threshold-based quality evaluation
   - Retry decision logic with configurable max attempts

### 5.3 Phase 3: Graph Orchestration (Week 3)

8. Build the LangGraph workflow (`graph.py`):
   - Define all 5 nodes
   - Implement sequential edges (Explorer → Planner → Executor → Auditor → Analyst)
   - Implement conditional edge from Auditor (accept vs. retry loop)
   - Set recursion limit and error handling
9. Implement the Business Analyst agent:
   - Business-oriented summary generation in natural language
   - Q&A capability for follow-up questions about results

### 5.4 Phase 4: Web Interface (Week 4)

10. Build the Streamlit application (`app.py`):
    - Welcome screen with pipeline architecture visualization
    - Sidebar with data source selection and parameter controls
    - Real-time pipeline progress tracking with expandable step details
    - Results dashboard with KPI metrics, business report, scatter chart, and Q&A chat
    - Session state management for pipeline persistence

### 5.5 Phase 5: Testing and Refinement (Week 5)

11. Test with all three datasets
12. Tune prompt engineering for Strategy Planner and Business Analyst
13. Adjust Auditor thresholds based on empirical results
14. UI polish and responsive design improvements

---

## 6. Clustering Algorithms

### 6.1 Supported Algorithms

| Algorithm | Strengths | Best For | Key Parameters |
|---|---|---|---|
| **KMeans** | Fast, scalable, interpretable | Spherical, equally-sized clusters | n_clusters, n_init, random_state |
| **DBSCAN** | Detects arbitrary shapes, handles noise | Datasets with outliers and non-convex clusters | eps, min_samples |
| **Agglomerative (Hierarchical)** | No need to pre-specify cluster count, produces dendrogram | Exploratory analysis, small-to-medium datasets | n_clusters, linkage |
| **Gaussian Mixture** | Probabilistic, soft assignments, handles overlapping clusters | Overlapping or elliptical clusters | n_components, covariance_type |

### 6.2 Quality Evaluation

The system uses the **Silhouette Score** as the primary quality metric:

- **Range:** -1 to 1 (higher is better)
- **>= 0.4:** EXCELLENT — well-separated clusters
- **>= 0.25:** MODERATE — acceptable but could be improved
- **< 0.25:** POOR — significant overlap or inappropriate algorithm choice

### 6.3 Data Preprocessing

All numerical features are standardized using `StandardScaler` (zero mean, unit variance) before clustering to ensure that features with larger scales do not dominate the distance calculations.

---

## 7. Web Interface Design

### 7.1 Technology

The frontend is built with **Streamlit**, a Python-based framework for rapid data application development. The interface follows a professional dashboard design with:

- **CSS variable-based theming** for consistent styling
- **Dark gradient sidebar** for controls and configuration
- **Card-based layout** for results display
- **KPI metric cards** with color-coded indicators
- **Expandable sections** for detailed pipeline logs
- **Interactive chat input** for post-analysis Q&A

### 7.2 Pages and Sections

| Section | Description |
|---|---|
| **Welcome Screen** | Project overview, pipeline architecture diagram, "How it works" guide |
| **Pipeline Runner** | Real-time progress bar, expandable step-by-step agent outputs |
| **Results Dashboard** | KPI metrics (algorithm, cluster count, score, attempts), business summary, scatter chart, Q&A chat |
| **Technical Details** | Cluster statistics, evaluation results, full pipeline log |

---

## 8. Team Responsibilities

This is a **single-person project**. All responsibilities — including system design, implementation, testing, documentation, and deployment — are carried out by one team member.

| Responsibility Area | Tasks |
|---|---|
| **System Architecture** | Design multi-agent graph, define state schema, plan data flow |
| **Backend Development** | Implement all 5 agent nodes, LangGraph workflow, LLM integration |
| **Machine Learning** | Clustering algorithm implementation, quality evaluation, feature engineering |
| **Frontend Development** | Streamlit dashboard, CSS theming, interactive components |
| **Data Management** | Dataset acquisition, cleaning, synthetic data generation |
| **Testing & QA** | Unit testing, integration testing, edge case validation |
| **Documentation** | Technical report, code comments, README |

---

## 9. Risk Assessment

| Risk | Likelihood | Impact | Mitigation |
|---|---|---|---|
| LLM API rate limiting or quota exhaustion | Medium | High | Implement exponential backoff retry logic (already designed with 5 retries and configurable delay) |
| LLM produces incorrect algorithm recommendation | Medium | Medium | Auditor agent validates results; retry mechanism allows recovery |
| Dataset quality issues (missing values, outliers) | Low | Medium | Data Explorer agent detects and reports issues; robust preprocessing |
| Streamlit session state conflicts | Low | Low | Careful session state management with explicit reset capability |
| Scikit-learn algorithm convergence issues | Low | Low | Default parameters chosen for reliability; timeout handling |

---

## 10. Expected Outcomes

Upon completion, the system will be able to:

1. **Autonomously segment customers** from any provided CSV dataset without manual algorithm selection
2. **Intelligently choose clustering strategies** based on data characteristics through LLM reasoning
3. **Self-assess result quality** and retry with alternative approaches when results are suboptimal
4. **Present findings** in both technical (metrics, charts) and business-friendly (natural language report) formats
5. **Support interactive exploration** through a Q&A interface for follow-up questions about the segmentation results

---

## Requirements Conformance

This section maps the project's mandatory requirements to the concrete code that
satisfies them, so the implementation can be verified directly.

### Requirement 1 — At least one autonomous decision loop (the agent decides what to do next)

**Satisfied.** The LangGraph workflow contains a cyclic, agent-driven decision
loop. After clustering, the **Auditor** (`agents/auditor.py`) does not apply a
fixed rule — an LLM judge inspects the result and returns an explicit
`ACCEPT` / `RETRY` verdict via the `judge_clustering` tool. The conditional edge
`route_after_audit` (`graph.py`) routes back to the **Strategy Planner**, which
reads the Auditor's feedback (`agents/strategy_planner.py`, `judge_reasoning`)
and autonomously chooses a *different* algorithm or parameters. The agent — not a
human and not a hard threshold — decides what to try next, up to `max_retries`.

### Requirement 2 — A tool-usage capability (Python execution, …)

**Satisfied.** Two genuine LLM-invoked tools are used:

- `run_python_code` (`agents/tools.py`) — executes an LLM-authored Python
  snippet in an isolated subprocess and returns stdout/stderr. The **Coder**
  inside `python_executor_node` (`agents/python_executor.py`) writes the
  clustering script and runs it through this tool, then the labels are read back
  and metrics are recomputed in-process for trust.
- `select_clustering_strategy` (`agents/strategy_planner.py`) — a tool the
  Strategy Planner calls to commit its algorithm/parameter choice.

A deterministic sklearn fallback guarantees the pipeline still produces a result
if generated code ever fails.

### Requirement 3 — An evaluation framework with an LLM in the loop checking success

**Satisfied.**

- **LLM in the loop:** the Auditor is itself an LLM judge
  (`judge_clustering` tool) that reads the silhouette score, cluster count, and
  per-cluster profiles and decides whether the first system succeeded
  (`ACCEPT`) or must retry (`RETRY`).
- **Demonstrating effectiveness:** `evaluate.py` is an evaluation harness that
  runs the full pipeline on every dataset in `data/`, records the judge verdict,
  quality score (1–5), silhouette, and retry count per dataset, computes an
  aggregate acceptance rate, and asks the LLM for a meta-evaluation. Results are
  written to `evaluation_report.md`.

```bash
python evaluate.py        # runs the evaluation framework
```

---

## References

1. LangGraph Documentation — [https://langchain-ai.github.io/langgraph/](https://langchain-ai.github.io/langgraph/)
2. LangChain Multi-Agent Patterns — [https://docs.langchain.com/oss/python/langchain/multi-agent](https://docs.langchain.com/oss/python/langchain/multi-agent)
3. Mall Customer Segmentation Dataset — [Kaggle](https://www.kaggle.com/datasets/vjchoudhary7/customer-segmentation-tutorial-in-python)
4. Online Retail Dataset — [UCI Machine Learning Repository](https://archive.ics.uci.edu/dataset/352/online+retail)
5. E-commerce Customer Behavior Dataset — [Kaggle](https://www.kaggle.com/datasets/uom190346a/e-commerce-customer-behavior-dataset)
6. Scikit-learn Clustering Documentation — [https://scikit-learn.org/stable/modules/clustering.html](https://scikit-learn.org/stable/modules/clustering.html)
7. Streamlit Documentation — [https://docs.streamlit.io/](https://docs.streamlit.io/)
8. E. Rendón, I. Abundez, A. Arizmendi, E. M. Quiroz, "Internal versus External cluster validation indexes," International Journal of Computers and Communications, 2011.
