"""
P3 FIX: GraphSAINT Baseline on Elliptic
=========================================
Runs a custom GraphSAINT-Node sampler (pure python to avoid torch-sparse)
on Elliptic with the same causal temporal split: train=1-34, val=35-40, test=41-49.
Reports PR-AUC, F1, ROC-AUC for 1 seed (42) and saves results.
Positions ACE vs Sampling: different tradeoff, complementary approaches.
"""
import sys, json, pickle, random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import networkx as nx
from torch_geometric.data import Data
from torch_geometric.nn import SAGEConv
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
GRAPH_PATH = ROOT / "data" / "processed" / "transaction_graph.pkl"
OUT_CSV    = ROOT / "results" / "final" / "graphsaint_results.csv"
OUT_JSON   = ROOT / "results" / "final" / "graphsaint_results.json"
SEED = 42

def set_seed(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(s)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
set_seed(SEED)

# ── Load Elliptic graph ──────────────────────────────────────────────────────
print("Loading Elliptic graph...")
with open(GRAPH_PATH, "rb") as f:
    G = pickle.load(f)

# Build node lists and features
nodes = list(G.nodes(data=True))
node_ids = [n for n, d in nodes]
node_idx  = {n: i for i, n in enumerate(node_ids)}
N = len(node_ids)

features, labels, timesteps = [], [], []
for nid, nd in nodes:
    feat = nd.get("features", nd.get("x", np.zeros(165)))
    features.append(feat)
    labels.append(nd.get("label", -1))
    timesteps.append(nd.get("time_step", 0))

features  = np.array(features, dtype=np.float32)
labels    = np.array(labels, dtype=np.int64)
timesteps = np.array(timesteps, dtype=np.int32)

# Build edge_index
edges = [(node_idx[u], node_idx[v]) for u, v in G.edges()
         if u in node_idx and v in node_idx]
edge_index = torch.tensor(edges, dtype=torch.long).t().contiguous()

# ── Temporal masks ───────────────────────────────────────────────────────────
train_mask = torch.tensor((timesteps <= 34) & (labels != -1), dtype=torch.bool)
val_mask   = torch.tensor((timesteps >= 35) & (timesteps <= 40) & (labels != -1), dtype=torch.bool)
test_mask  = torch.tensor((timesteps >= 41) & (labels != -1), dtype=torch.bool)

labels_clean = labels.copy()
labels_clean[labels_clean == -1] = 0

x     = torch.tensor(features, dtype=torch.float32)
y     = torch.tensor(labels_clean, dtype=torch.long)
data  = Data(x=x, edge_index=edge_index, y=y,
             train_mask=train_mask, val_mask=val_mask, test_mask=test_mask)

print(f"Nodes: {N}, Edges: {edge_index.shape[1]}")
print(f"Train: {train_mask.sum()}, Val: {val_mask.sum()}, Test: {test_mask.sum()}")

train_labels = y[train_mask].numpy()
fraud_w = (train_labels==0).sum() / max((train_labels==1).sum(), 1)
weight  = torch.tensor([1.0, float(fraud_w)], dtype=torch.float32).to(device)

# ── Custom GraphSAINT-Node Sampler ──────────────────────────────────────────
# Simply sample random nodes and extract their induced subgraph
train_nodes = torch.nonzero(train_mask, as_tuple=True)[0]
def sample_graphsaint_batch(batch_size=2000):
    idx = torch.randperm(train_nodes.size(0))[:batch_size]
    sampled = train_nodes[idx].tolist()
    # To get edges, we need a boolean mask of sampled nodes
    in_subgraph = torch.zeros(N, dtype=torch.bool)
    in_subgraph[sampled] = True
    # Filter edges
    u, v = edge_index
    edge_mask = in_subgraph[u] & in_subgraph[v]
    sub_edge_index = edge_index[:, edge_mask]
    
    # Remap node IDs
    unique_nodes = torch.tensor(sampled, dtype=torch.long)
    node_map = {n.item(): i for i, n in enumerate(unique_nodes)}
    
    # We only care about edges between sampled nodes
    mapped_u = torch.tensor([node_map[ui.item()] for ui in sub_edge_index[0]], dtype=torch.long)
    mapped_v = torch.tensor([node_map[vi.item()] for vi in sub_edge_index[1]], dtype=torch.long)
    if len(mapped_u) > 0:
        mapped_ei = torch.stack([mapped_u, mapped_v], dim=0)
    else:
        mapped_ei = torch.zeros((2, 0), dtype=torch.long)
        
    sub_x = x[unique_nodes]
    sub_y = y[unique_nodes]
    return sub_x.to(device), mapped_ei.to(device), sub_y.to(device)


# ── Model ────────────────────────────────────────────────────────────────────
class SamplingSAGE(torch.nn.Module):
    def __init__(self, in_c=165, hid=128, out=2):
        super().__init__()
        self.c1 = SAGEConv(in_c, hid)
        self.c2 = SAGEConv(hid, out)
    def forward(self, x, ei):
        return self.c2(F.relu(self.c1(x, ei)), ei)

model = SamplingSAGE().to(device)
opt   = torch.optim.Adam(model.parameters(), lr=0.001)

# ── Training ──────────────────────────────────────────────────────────────────
best_val_pr, best_state = 0.0, None
print("Training GraphSAINT-Node (30 epochs)...")
batches_per_epoch = len(train_nodes) // 2000 + 1
for epoch in range(30):
    model.train()
    total_loss = 0.0
    for _ in range(batches_per_epoch):
        opt.zero_grad()
        sub_x, sub_ei, sub_y = sample_graphsaint_batch(2000)
        out  = model(sub_x, sub_ei)
        loss = F.cross_entropy(out, sub_y, weight=weight)
        loss.backward(); opt.step()
        total_loss += loss.item()

    model.eval()
    with torch.no_grad():
        full_out = model(data.x.to(device), data.edge_index.to(device))
        vp = F.softmax(full_out[val_mask], dim=1)[:,1].cpu().numpy()
        vl = y[val_mask].numpy()
        if vl.sum() > 0:
            val_pr = average_precision_score(vl, vp)
            if val_pr > best_val_pr:
                best_val_pr = val_pr
                best_state  = {k: v.clone() for k,v in model.state_dict().items()}
    if (epoch+1) % 10 == 0:
        print(f"  Epoch {epoch+1}: loss={total_loss:.4f}, val_PR-AUC={val_pr:.4f}")

if best_state: model.load_state_dict(best_state)

# ── Test evaluation ───────────────────────────────────────────────────────────
model.eval()
with torch.no_grad():
    out = model(data.x.to(device), data.edge_index.to(device))
    probs = F.softmax(out[test_mask], dim=1)[:,1].cpu().numpy()
    preds = (probs >= 0.5).astype(int)
    tlabs = y[test_mask].numpy()

pr_auc  = average_precision_score(tlabs, probs)
f1      = f1_score(tlabs, preds, zero_division=0)
roc_auc = roc_auc_score(tlabs, probs)

print(f"\n{'='*50}")
print(f"GraphSAINT-Node Sampling (Elliptic, Seed={SEED})")
print(f"  PR-AUC:  {pr_auc:.4f}")
print(f"  F1:      {f1:.4f}")
print(f"  ROC-AUC: {roc_auc:.4f}")
print(f"{'='*50}")
print(f"\nComparison:")
print(f"  ACE GraphSAGE (5-seed mean): PR-AUC=0.3977, F1=0.4183")
print(f"  GraphSAINT    (1-seed):      PR-AUC={pr_auc:.4f}, F1={f1:.4f}")
print(f"  Note: PyG Sampling is for TRAINING; ACE is an INFERENCE router.")
print(f"  These are complementary approaches, not direct competitors.")

result = {"method": "GraphSAINT-Node", "backbone": "GraphSAGE", "seed": SEED,
          "dataset": "Elliptic", "num_sampled_nodes": 2000,
          "pr_auc": float(pr_auc), "f1": float(f1), "roc_auc": float(roc_auc),
          "note": "Training-time sampler; inference on full graph"}

pd.DataFrame([result]).to_csv(OUT_CSV, index=False)
with open(OUT_JSON, "w") as f:
    json.dump(result, f, indent=2)
print(f"\nSaved: {OUT_CSV}")
