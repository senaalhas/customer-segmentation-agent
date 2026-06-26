import pandas as pd
import numpy as np
from .state import AgentState


def data_explorer_node(state: AgentState) -> dict:
    """Loads CSV data, checks quality, and selects features for clustering."""
    df = pd.read_csv(state["csv_path"])

    head = df.head(10).to_string()
    stats = df.describe().to_string()
    info = str(df.dtypes)
    missing = df.isnull().sum()
    missing_str = missing[missing > 0].to_string() if missing.sum() > 0 else "No missing values found."

    # Fill missing values with median (numeric) or mode (categorical)
    if missing.sum() > 0:
        for col in df.columns:
            if df[col].isnull().sum() > 0:
                if df[col].dtype in [np.float64, np.int64, float, int]:
                    df[col].fillna(df[col].median(), inplace=True)
                else:
                    df[col].fillna(df[col].mode()[0], inplace=True)
        df.to_csv(state["csv_path"], index=False)

    # Identify numeric columns, excluding ID-like columns
    numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for col in numeric_cols[:]:
        if 'id' in col.lower():
            numeric_cols.remove(col)

    # Prefer income + spending columns
    preferred_keywords = ['income', 'spending', 'score', 'revenue', 'purchase', 'amount']
    selected = [c for c in numeric_cols if any(k in c.lower() for k in preferred_keywords)]

    if len(selected) < 2:
        selected = numeric_cols[:2]

    return {
        "df_head": head,
        "df_stats": stats,
        "df_info": info,
        "missing_values": missing_str,
        "n_rows": len(df),
        "n_cols": len(df.columns),
        "columns": list(df.columns),
        "selected_features": selected[:2],
        "status": "data_explored",
        "messages": [
            f"[Data Explorer] Dataset loaded: {len(df)} rows, {len(df.columns)} columns",
            f"[Data Explorer] Selected features for clustering: {selected[:2]}",
            f"[Data Explorer] Missing values: {missing_str}",
        ],
    }
