"""Generate 5 test CSV datasets for different segmentation scenarios."""
import pandas as pd
import numpy as np

np.random.seed(42)
DATA_DIR = "data"


def scenario_1_well_separated():
    """5 clearly separated customer segments — ideal case."""
    segments = [
        {"income": (15, 35), "spending": (5, 25),  "age": (30, 55), "n": 50},
        {"income": (15, 40), "spending": (70, 98), "age": (18, 28), "n": 40},
        {"income": (45, 75), "spending": (30, 60), "age": (28, 50), "n": 50},
        {"income": (80, 140),"spending": (60, 100),"age": (32, 58), "n": 40},
        {"income": (80, 137),"spending": (5, 35),  "age": (35, 65), "n": 40},
    ]
    records = []
    cid = 1
    for s in segments:
        for _ in range(s["n"]):
            records.append({
                "CustomerID": cid,
                "Gender": np.random.choice(["Male", "Female"]),
                "Age": int(np.random.randint(s["age"][0], s["age"][1] + 1)),
                "Annual_Income_k": int(np.random.randint(s["income"][0], s["income"][1] + 1)),
                "Spending_Score": int(np.random.randint(s["spending"][0], s["spending"][1] + 1)),
            })
            cid += 1
    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(f"{DATA_DIR}/01_well_separated.csv", index=False)
    print("01_well_separated.csv — 5 distinct segments, 220 rows")


def scenario_2_overlapping():
    """Clusters with significant overlap — harder to separate."""
    records = []
    cid = 1
    for _ in range(300):
        group = np.random.choice([0, 1, 2])
        base_income = 50 + group * 20 + np.random.normal(0, 25)
        base_spending = 40 + group * 15 + np.random.normal(0, 20)
        records.append({
            "CustomerID": cid,
            "Gender": np.random.choice(["Male", "Female"]),
            "Age": int(np.clip(np.random.randint(20, 60) + np.random.normal(0, 8), 18, 70)),
            "Annual_Income_k": int(np.clip(base_income, 10, 150)),
            "Spending_Score": int(np.clip(base_spending, 1, 100)),
        })
        cid += 1
    df = pd.DataFrame(records)
    df.to_csv(f"{DATA_DIR}/02_overlapping_clusters.csv", index=False)
    print("02_overlapping_clusters.csv — 3 overlapping clusters, 300 rows")


def scenario_3_density_varying():
    """Clusters with different densities — DBSCAN should shine."""
    records = []
    cid = 1
    # Dense cluster
    for _ in range(150):
        records.append({
            "CustomerID": cid,
            "Gender": np.random.choice(["Male", "Female"]),
            "Age": int(np.random.randint(25, 40)),
            "Annual_Income_k": int(np.clip(60 + np.random.normal(0, 5), 40, 80)),
            "Spending_Score": int(np.clip(70 + np.random.normal(0, 5), 50, 95)),
        })
        cid += 1
    # Sparse cluster
    for _ in range(50):
        records.append({
            "CustomerID": cid,
            "Gender": np.random.choice(["Male", "Female"]),
            "Age": int(np.random.randint(30, 60)),
            "Annual_Income_k": int(np.clip(100 + np.random.normal(0, 20), 60, 140)),
            "Spending_Score": int(np.clip(20 + np.random.normal(0, 15), 1, 50)),
        })
        cid += 1
    # Noise points
    for _ in range(30):
        records.append({
            "CustomerID": cid,
            "Gender": np.random.choice(["Male", "Female"]),
            "Age": int(np.random.randint(18, 65)),
            "Annual_Income_k": int(np.random.randint(20, 130)),
            "Spending_Score": int(np.random.randint(10, 90)),
        })
        cid += 1
    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(f"{DATA_DIR}/03_varying_density.csv", index=False)
    print("03_varying_density.csv — clusters with varying density + noise, 230 rows")


def scenario_4_many_small_clusters():
    """8 small clusters — tests if algorithm can find the right k."""
    centers = [
        (20, 80), (40, 20), (60, 80), (80, 20),
        (30, 50), (70, 50), (50, 90), (50, 10),
    ]
    records = []
    cid = 1
    for cx, cy in centers:
        for _ in range(30):
            records.append({
                "CustomerID": cid,
                "Gender": np.random.choice(["Male", "Female"]),
                "Age": int(np.random.randint(18, 65)),
                "Annual_Income_k": int(np.clip(cx + np.random.normal(0, 6), 5, 145)),
                "Spending_Score": int(np.clip(cy + np.random.normal(0, 6), 1, 99)),
            })
            cid += 1
    df = pd.DataFrame(records).sample(frac=1, random_state=42).reset_index(drop=True)
    df.to_csv(f"{DATA_DIR}/04_many_small_clusters.csv", index=False)
    print("04_many_small_clusters.csv — 8 small clusters, 240 rows")


def scenario_5_no_clear_structure():
    """Uniform random distribution — no real clusters, tests retry mechanism."""
    records = []
    cid = 1
    for _ in range(300):
        records.append({
            "CustomerID": cid,
            "Gender": np.random.choice(["Male", "Female"]),
            "Age": int(np.random.randint(18, 65)),
            "Annual_Income_k": int(np.random.randint(15, 140)),
            "Spending_Score": int(np.random.randint(5, 95)),
        })
        cid += 1
    df = pd.DataFrame(records)
    df.to_csv(f"{DATA_DIR}/05_no_clear_clusters.csv", index=False)
    print("05_no_clear_clusters.csv — uniform random distribution, 300 rows")


if __name__ == "__main__":
    scenario_1_well_separated()
    scenario_2_overlapping()
    scenario_3_density_varying()
    scenario_4_many_small_clusters()
    scenario_5_no_clear_structure()
    print("\n5 test CSV files generated.")
