import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.research import data as D
from src.dashboard.research import ui

ui.setup("ACE vs random routing", "If ACE's score picks the right depth for each transaction, ACE should be more "
         "accurate than random routing that uses the same mix of depths, at every neighbourhood size.")
_, metric, seeds = ui.sidebar(seeds_from="budget_seed")
ui.missing("budget_seed", "thresholds")
ui.answer_for("sweep")
ui.how_to_read(
    "- Each **line** is one routing strategy. Each **dot** is one neighbourhood size (average number of "
    "transactions the model looks at), averaged over 10 training runs.\n"
    "- **Higher is better.** If ACE's routing helped, the blue ACE line would sit clearly above the orange "
    "random line.\n"
    "- The grey markers are the simple baselines: always 1, 2 or 3 hops.\n"
    "- Tick **Show spread across runs** to see how much the result varies between training runs; the "
    "overlap is why no difference is significant.")

df = D.budget_df(seeds)
if df.empty:
    st.warning("No seeds selected.")
    st.stop()
S = D.budget_summary(df)
order = D.budget_order()
name = D.METRIC_NAMES[metric]
n = df.seed.nunique()
SRC = D.caption(D.P["budget_seed"], n)

LABEL = {"ACE": "ACE", "Random-Matched": "Random routing (same mix)", "Inverse-ACE": "Inverse-ACE (rule reversed)"}
t1, t2 = st.columns(2)
spread = t1.toggle("Show spread across runs (± 1 SD)", value=False)
pareto = t2.toggle("Show best trade-off line (Pareto front)", value=False,
                   help="Connects the setups that reach the highest accuracy for their neighbourhood size.")
fig = go.Figure()
for strat in ["ACE", "Random-Matched", "Inverse-ACE"]:
    s = S[S.strategy == strat].copy()
    s["o"] = s.budget.map({b: i for i, b in enumerate(order)})
    s = s.sort_values("avg_nodes_mean")
    x, y, sd = s.avg_nodes_mean, s[f"{metric}_mean"], s[f"{metric}_sd"].fillna(0)
    col = D.COLORS[strat]
    if spread:
        fig.add_trace(go.Scatter(x=np.r_[x, x[::-1]], y=np.r_[y + sd, (y - sd)[::-1]], fill="toself",
                                 fillcolor=D.rgba(col, 0.12), line=dict(width=0), hoverinfo="skip",
                                 showlegend=False))
    fig.add_trace(go.Scatter(x=x, y=y, mode="lines+markers", name=LABEL[strat], line=dict(color=col, width=3),
                             marker=dict(size=10, color=col, line=dict(color="#0a0b0e", width=2)),
                             customdata=np.c_[s.budget, s.n_seeds, sd],
                             hovertemplate=f"{strat}<br>budget %{{customdata[0]}}<br>avg nodes %{{x:.2f}}"
                                           f"<br>{name} %{{y:.4f}} ± %{{customdata[2]:.4f}}<br>n=%{{customdata[1]}}<extra></extra>"))
for f in ["Fixed-1", "Fixed-2", "Fixed-3"]:
    s = S[S.strategy == f]
    if len(s):
        fig.add_trace(go.Scatter(x=s.avg_nodes_mean, y=s[f"{metric}_mean"], mode="markers+text",
                                 name=f"{f} (always {f[-1]} hop{'s' if f[-1] != '1' else ''})",
                                 text=[f], textposition="top center", textfont=dict(color=D.TEXT2, size=14),
                                 error_y=dict(array=s[f"{metric}_sd"], color=D.COLORS[f]) if spread else None,
                                 marker=dict(size=14, symbol=D.MARKERS[f], color=D.COLORS[f],
                                             line=dict(color="#0a0b0e", width=2))))
if pareto:   # fewest nodes for the highest mean metric, over all configs
    P = S.sort_values(["avg_nodes_mean", f"{metric}_mean"], ascending=[True, False])
    front, best = [], -np.inf
    for _, r in P.iterrows():
        if r[f"{metric}_mean"] > best:
            front.append(r)
            best = r[f"{metric}_mean"]
    fig.add_trace(go.Scatter(x=[r.avg_nodes_mean for r in front], y=[r[f"{metric}_mean"] for r in front],
                             mode="lines", name="Best trade-off (Pareto front, means)",
                             line=dict(color=D.TEXT, dash="dot", width=2),
                             hovertext=[r.config for r in front], hoverinfo="text"))
fig.update_layout(xaxis_title="neighbourhood size (average transactions looked at per prediction)",
                  yaxis_title=f"{name} (higher is better)",
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
st.plotly_chart(D.style(fig, 520), width="stretch")
st.caption(SRC + ". Each point is the mean over the training runs" + (", band = ± 1 SD" if spread else "") +
           f". Sizes were fixed on training data before any model was trained ({D.rel(D.P['thresholds'])}); "
           "the x-axis shows the size actually used on the test data.")

ui.theme.section("STATISTICAL DETAILS: ACE MINUS RANDOM ROUTING, PER SIZE")
T = D.budget_tests(df, "ACE_vs_Random")
t = T[T.metric == metric].copy()
t["o"] = t.budget.map({b: i for i, b in enumerate(order)})
t = t.sort_values("o")
colors = [D.COLORS["ACE"] if (sig and d > 0) else D.COLORS["Random-Matched"] if sig else "#8f8e86"
          for sig, d in zip(t.significant_holm, t.delta)]
fig = go.Figure(go.Scatter(
    x=t.budget, y=t.delta, mode="markers", marker=dict(size=14, color=colors, line=dict(color="#0a0b0e", width=2)),
    error_y=dict(type="data", symmetric=False, array=t.ci_hi - t.delta, arrayminus=t.delta - t.ci_lo, color=D.TEXT2),
    text=[("Holm p = %.3g" % p) + (" ★" if s else "") for p, s in zip(t.p_holm, t.significant_holm)],
    textposition="top center", hovertemplate="budget %{x}<br>Δ %{y:+.4f}<br>%{text}<extra></extra>"))
fig.add_hline(y=0, line=dict(color=D.TEXT2, width=1))
fig.update_layout(xaxis_title="target neighbourhood size (set on training data)",
                  yaxis_title=f"{name}: ACE minus random", xaxis_type="category")
st.markdown("Above the zero line means ACE did better. A bar that crosses zero means the difference could be chance.")
st.plotly_chart(D.style(fig, 360), width="stretch")
st.caption(SRC + ". Bars: 95% confidence interval of the paired difference across runs. ★ / colour = significant "
           "after Holm correction across sizes; grey = not significant.")

T2 = D.budget_tests(df, "ACE_vs_Inverse")
st.markdown(f"**ACE vs random routing:** {D.budget_callout(T, metric)}")
st.markdown(f"**Check of the score's direction (ACE vs Inverse-ACE):** "
            f"{D.budget_callout(T2, metric, 'ACE', 'Inverse-ACE')}")
