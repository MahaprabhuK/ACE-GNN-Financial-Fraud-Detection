import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import plotly.graph_objects as go
import streamlit as st

from src.dashboard.research import data as D
from src.dashboard.research import ui

ui.setup("Layers vs hops", "A model with 2 layers can only pass information 2 steps, so transactions 3 hops away "
         "never reach the one being judged. What happens when the number of layers matches the neighbourhood depth?")
_, metric, seeds = ui.sidebar(seeds_from="depth_seed")
ui.missing("depth_seed")
ui.answer_for("depth")
ui.how_to_read(
    "- Bars are grouped by **neighbourhood** (always 1, 2 or 3 hops, or ACE's choice).\n"
    "- Bar colour is the **number of model layers** (1, 2 or 3).\n"
    "- **Higher is better.** Compare bars within a group: same neighbourhood, different number of layers.\n"
    "- The thin lines on top of each bar show the spread across the 10 training runs.")

df = D.depth_df(seeds)
if df.empty:
    st.warning("No seeds selected.")
    st.stop()
name = D.METRIC_NAMES[metric]
S = D.summarise(df, ["config", "layers", "context"])
SRC = D.caption(D.P["depth_seed"], df.seed.nunique())
LAYER_COLORS = {1: "#c3c2b7", 2: D.COLORS["Random-Matched"], 3: D.COLORS["ACE"]}

fig = go.Figure()
for L in (1, 2, 3):
    s = S[S.layers == L]
    fig.add_trace(go.Bar(x=s.context, y=s[f"{metric}_mean"], name=f"{L} layer" + ("s" if L > 1 else ""),
                         error_y=dict(array=s[f"{metric}_sd"], color=D.TEXT2), marker_color=LAYER_COLORS[L],
                         marker_line=dict(color="#0a0b0e", width=2),
                         customdata=s[["config", "n_seeds"]].values,
                         hovertemplate="%{customdata[0]}<br>" + name + " %{y:.4f}<br>n=%{customdata[1]}<extra></extra>"))
fig.update_layout(barmode="group", xaxis_title="neighbourhood", yaxis_title=f"{name} (higher is better)",
                  legend=dict(title="model layers"),
                  xaxis=dict(categoryorder="array", categoryarray=["Fixed-1", "Fixed-2", "Fixed-3", "ACE"],
                             tickvals=["Fixed-1", "Fixed-2", "Fixed-3", "ACE"],
                             ticktext=["always 1 hop", "always 2 hops", "always 3 hops", "ACE's choice"]))
st.plotly_chart(D.style(fig, 460), width="stretch")
st.caption(SRC + ". Mean ± SD over runs. The 2-layer bars are the same runs as on 'ACE vs random routing'.")

T = D.depth_tests(df)
st.markdown(f"**In numbers:** {D.depth_callout(T, metric)}")
ui.theme.section("STATISTICAL DETAILS")
PLAIN = {"L3_h3": "3 layers, 3 hops", "fixed3": "2 layers, 3 hops", "L3_ace": "3 layers, ACE",
         "ace_default": "2 layers, ACE", "L1_h1": "1 layer, 1 hop", "fixed1": "2 layers, 1 hop",
         "fixed2": "2 layers, 2 hops"}
t = T[T.metric == metric][["a", "b", "n", "delta", "ci_lo", "ci_hi", "p_holm", "significant_holm"]].copy()
t["a"], t["b"] = t.a.map(PLAIN), t.b.map(PLAIN)
t.columns = ["setup A", "setup B", "runs", "A minus B", "95% CI low", "95% CI high", "p (Holm)", "significant"]
st.dataframe(t.style.format({c: "{:+.4f}" for c in ["A minus B", "95% CI low", "95% CI high"]} | {"p (Holm)": "{:.3g}"}),
             width="stretch", hide_index=True)
st.caption(SRC + ". Paired t-test across runs, Holm correction across the five comparisons (per measure).")
