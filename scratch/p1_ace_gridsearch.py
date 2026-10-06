"""
P1 FIX: ACE Formula Weight Grid Search
=======================================
Grid-search alpha (degree_deficit weight) on VALIDATION set using existing
GraphSAGE ACE checkpoints (no retraining). Pick best alpha per seed, evaluate
on TEST set, and compare to Random-matched (0.4380 +/- 0.0409).

Architecture:  2-layer GraphSAGE, in=165, hidden=64, out=2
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
from src.graph.temporal_graph import get_temporal_neighbors, extract_causal_subgraph

GRAPH_PATH  = ROOT / "data" / "processed" / "transaction_graph.pkl"
MASTER_CSV  = ROOT / "results" / "final" / "per_seed_master.csv"
OUT_CSV     = ROOT / "results" / "final" / "ace_gridsearch_results.csv"
OUT_JSON    = ROOT / "results" / "final" / "ace_gridsearch_results.json"

SEEDS  = [42, 123, 456, 789, 2024]
ALPHAS = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
VAL_TS, TEST_TS = set(range(35,41)), set(range(41,50))
T1, T2, TOL = 0.8600, 0.9300, 1e-6
TOP_K = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

class GraphSAGESmall(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.conv1 = SAGEConv(165, 64)
        self.conv2 = SAGEConv(64, 2)
    def forward(self, x, edge_index):
        x = F.relu(self.conv1(x, edge_index))
        return self.conv2(x, edge_index)

def set_seed(s): random.seed(s); np.random.seed(s); torch.manual_seed(s)

def load_graph():
    print("Loading graph..."); 
    with open(GRAPH_PATH,"rb") as f: return pickle.load(f)

def get_nodes(graph, ts_set):
    return [n for n,d in graph.nodes(data=True)
            if d.get("time_step") in ts_set and d.get("label",-1)!=-1]

def complexity(graph, node_id, alpha):
    nd = graph.nodes[node_id]; t = nd.get("time_step",49)
    deg = min(graph.degree(node_id)/10.0, 1.0)
    nbrs = get_temporal_neighbors(graph, node_id, hops=1, target_time_step=t)
    dens = nx.density(graph.subgraph(nbrs).to_undirected()) if len(nbrs)>1 else 0.0
    return alpha*(1-deg) + (1-alpha)*(1-dens)

def hop_depth(c):
    return 1 if c < T1-TOL else (2 if c < T2-TOL else 3)

def build_data(graph, node_id, alpha):
    nd = graph.nodes[node_id]; t = nd.get("time_step",49)
    c = complexity(graph, node_id, alpha); h = hop_depth(c)
    nbrs = get_temporal_neighbors(graph, node_id, hops=h, target_time_step=t)
    ranked = sorted(nbrs, key=lambda n: graph.degree(n), reverse=True)[:TOP_K]
    selected = [node_id] + ranked
    sg = extract_causal_subgraph(graph, selected, target_time_step=t)
    nl = list(sg.nodes()); nm = {n:i for i,n in enumerate(nl)}
    feats = [sg.nodes[n].get("features", sg.nodes[n].get("x", np.zeros(165))) for n in nl]
    x = torch.tensor(np.array(feats, dtype=np.float32))
    edges = [(nm[u],nm[v]) for u,v in sg.edges() if u in nm and v in nm]
    ei = torch.tensor(edges,dtype=torch.long).t().contiguous() if edges else torch.zeros((2,0),dtype=torch.long)
    return Data(x=x, edge_index=ei), nm[node_id], nd.get("label",-1)

def evaluate(graph, model, nodes, alpha):
    probs, preds, labels = [], [], []
    with torch.no_grad():
        for nid in nodes:
            try:
                d, ti, lab = build_data(graph, nid, alpha)
                if lab == -1: continue
                d = d.to(device)
                p = F.softmax(model(d.x, d.edge_index)[ti], dim=0)[1].item()
                probs.append(p); preds.append(int(p>=0.5)); labels.append(lab)
            except: pass
    if len(labels)<5 or sum(labels)==0: return 0.0, 0.0, 0.0
    return (average_precision_score(labels,probs),
            f1_score(labels,preds,zero_division=0),
            roc_auc_score(labels,probs))

def main():
    graph = load_graph()
    df = pd.read_csv(MASTER_CSV)
    val_nodes  = get_nodes(graph, VAL_TS)
    test_nodes = get_nodes(graph, TEST_TS)
    print(f"Val={len(val_nodes)}, Test={len(test_nodes)}")

    rows, summary_test = [], []
    best_alphas = {}

    for seed in SEEDS:
        set_seed(seed)
        ckpt_row = df[(df.architecture=="GraphSAGE")&(df.method=="ACE")&(df.seed==seed)]
        if len(ckpt_row)==0: print(f"[{seed}] No row"); continue
        ckpt = ROOT / ckpt_row.iloc[0]["checkpoint_path"]
        if not ckpt.exists(): print(f"[{seed}] Missing {ckpt}"); continue

        model = GraphSAGESmall().to(device)
        model.load_state_dict(torch.load(ckpt, map_location=device, weights_only=False))
        model.eval()
        print(f"\n[Seed {seed}]")

        val_pr = {}
        for alpha in ALPHAS:
            pr, _, _ = evaluate(graph, model, val_nodes, alpha)
            val_pr[alpha] = pr
            print(f"  alpha={alpha:.1f}  val_PR-AUC={pr:.4f}")

        best_a = max(val_pr, key=val_pr.get)
        best_alphas[seed] = best_a
        print(f"  >> Best alpha={best_a:.1f}")

        test_pr_best, test_f1_best, test_roc_best = evaluate(graph, model, test_nodes, best_a)
        test_pr_orig, test_f1_orig, test_roc_orig = evaluate(graph, model, test_nodes, 0.7)

        print(f"  TEST original(0.7): PR-AUC={test_pr_orig:.4f}")
        print(f"  TEST best({best_a:.1f}):   PR-AUC={test_pr_best:.4f}")

        summary_test.append({
            "seed": seed, "best_alpha": best_a,
            "test_pr_orig": test_pr_orig, "test_pr_best": test_pr_best,
            "test_f1_best": test_f1_best, "test_roc_best": test_roc_best,
        })
        for alpha, vpr in val_pr.items():
            rows.append({"seed":seed,"alpha":alpha,"val_pr_auc":vpr,
                         "is_best":(alpha==best_a)})

    pd.DataFrame(rows).to_csv(OUT_CSV, index=False)

    if summary_test:
        st = pd.DataFrame(summary_test)
        m_best = st.test_pr_best.mean()
        s_best = st.test_pr_best.std(ddof=1) if len(st)>1 else 0
        m_orig = st.test_pr_orig.mean()
        print(f"\n{'='*60}")
        print(f"RESULT (GraphSAGE ACE, N={len(st)} seeds)")
        print(f"  Original alpha=0.70:  {m_orig:.4f}")
        print(f"  Best-alpha (val-tuned): {m_best:.4f} +/- {s_best:.4f}")
        print(f"  Random-matched:         0.4380 +/- 0.0409")
        print(f"  Gap vs random: {m_best-0.4380:+.4f}")
        print(f"{'='*60}")
        out = {"original_0.7_pr_auc": float(m_orig),
               "best_alpha_pr_auc_mean": float(m_best),
               "best_alpha_pr_auc_std": float(s_best),
               "random_matched_pr_auc": 0.4380,
               "per_seed": st.to_dict("records")}
        with open(OUT_JSON,"w") as f: json.dump(out, f, indent=2)
        print(f"Saved: {OUT_CSV}, {OUT_JSON}")

if __name__=="__main__": main()
