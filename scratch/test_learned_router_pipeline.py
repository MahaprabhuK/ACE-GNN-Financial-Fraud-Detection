import time
import pickle
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, accuracy_score

ROOT = Path(r"c:\Users\Mahaprabhu K\Studies\DSP\ACE-GNN-Financial-Fraud-Detection")
PROCESSED_DATA = ROOT / "data" / "processed"

# Load transactions and graph
transactions = pd.read_csv(PROCESSED_DATA / "processed_transactions.csv")
with open(PROCESSED_DATA / "transaction_graph.pkl", "rb") as f:
    graph = pickle.load(f)

node_ids = list(graph.nodes())
node_to_index = {node_id: idx for idx, node_id in enumerate(node_ids)}

transactions = transactions[transactions["txId"].isin(node_to_index)].copy()
transactions["node_index"] = transactions["txId"].map(node_to_index)
transactions = transactions.sort_values("node_index").reset_index(drop=True)

# Split indices
train_mask = (transactions["time_step"] >= 1) & (transactions["time_step"] <= 34)
val_mask = (transactions["time_step"] >= 35) & (transactions["time_step"] <= 40)
test_mask = (transactions["time_step"] >= 41) & (transactions["time_step"] <= 49)

train_df = transactions[train_mask].reset_index(drop=True)
val_df = transactions[val_mask].reset_index(drop=True)
test_df = transactions[test_mask].reset_index(drop=True)

print(f"Train txs: {len(train_df):,}, Val txs: {len(val_df):,}, Test txs: {len(test_df):,}")

# Feature extraction helper
def extract_causal_router_features(df, graph):
    features = []
    t0 = time.perf_counter()
    for idx, row in df.iterrows():
        tx_id = int(row["txId"])
        t_step = int(row["time_step"])
        
        # 1-hop temporal neighbors
        nbrs = [u for u in graph.neighbors(tx_id) if graph.nodes[u].get("time_step", 49) <= t_step]
        deg_1hop = len(nbrs)
        
        if deg_1hop == 0:
            density_1hop = 0.0
            mean_nbr_deg = 0.0
            max_nbr_deg = 0.0
        else:
            # Density among neighbors
            sub_nodes = set(nbrs)
            edges_count = 0
            nbr_degs = []
            for u in nbrs:
                u_deg = len([w for w in graph.neighbors(u) if graph.nodes[w].get("time_step", 49) <= t_step])
                nbr_degs.append(u_deg)
                for v in graph.neighbors(u):
                    if v in sub_nodes and graph.nodes[v].get("time_step", 49) <= t_step:
                        edges_count += 1
            edges_count //= 2
            
            density_1hop = (2.0 * edges_count) / (deg_1hop * (deg_1hop - 1)) if deg_1hop > 1 else 0.0
            mean_nbr_deg = float(np.mean(nbr_degs))
            max_nbr_deg = float(np.max(nbr_degs))
            
        features.append([deg_1hop, density_1hop, mean_nbr_deg, max_nbr_deg])
        
    elapsed = time.perf_counter() - t0
    print(f"Extracted router features for {len(df):,} transactions in {elapsed:.2f}s")
    return np.array(features, dtype=np.float32)

print("\nExtracting features for train set...")
X_train_router = extract_causal_router_features(train_df, graph)
print(f"Features shape: {X_train_router.shape}")
print(f"First 3 rows:\n{X_train_router[:3]}")
