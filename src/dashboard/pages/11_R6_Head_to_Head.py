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

ui.setup("All comparisons", "Every setup in the study compared with ACE at its default settings, run by run. "
         "For readers who want to check the numbers behind the summary pages.")
_, metric, seeds = ui.sidebar(seeds_from="budget_seed")
ui.missing("budget_seed")
ui.how_to_read(
    "- **Table:** one row per setup. *delta* = that setup's score minus ACE's (positive = the setup beat ACE). "
    "Rows in **grey** are not significantly different from ACE; coloured rows are.\n"
    "- Setup names: `ace_6.81` = ACE tuned to an average of 6.81 neighbours; `rand_…` = random routing with the "
    "same mix; `inv_…` = ACE's rule reversed; `fixed1/2/3` = always 1, 2 or 3 hops; `default` = ACE's original "
    "settings.\n"
    "- **Chart:** every dot is one training run, so you can see how much results vary from run to run.")

df = D.budget_df(seeds)
if df.empty:
    st.warning("No seeds selected.")
    st.stop()
name = D.METRIC_NAMES[metric]
n = df.seed.nunique()
SRC = D.caption(D.P["budget_seed"], n)
S = D.budget_summary(df).set_index("config")
H = D.head_to_head(df)
h = H[H.metric == metric].set_index("a")

rows = []
for c in S.index:
    r = dict(config=c, strategy=S.loc[c, "strategy"], budget=S.loc[c, "budget"], n=int(S.loc[c, "n_seeds"]),
             nodes=round(S.loc[c, "avg_nodes_mean"], 2))
    for m in D.METRICS:
        r[D.METRIC_NAMES[m]] = f"{S.loc[c, f'{m}_mean']:.4f} ± {S.loc[c, f'{m}_sd']:.4f}"
    if c in h.index:
        x = h.loc[c]
        r.update(delta=x.delta, ci=f"[{x.ci_lo:+.4f}, {x.ci_hi:+.4f}]", p=x.p_t, p_holm=x.p_holm, dz=x.dz,
                 sig=bool(x.significant_holm))
    rows.append(r)
import pandas as pd  # noqa: E402
tab = pd.DataFrame(rows)


def shade(row):
    if "sig" not in row or pd.isna(row.get("sig")) or not row["sig"]:
        return ["color: #8f8e86"] * len(row)
    col = D.COLORS["ACE"] if row["delta"] < 0 else D.COLORS["Random-Matched"]   # delta = config − ACE
    return [f"color: {col}; font-weight: 600"] * len(row)


st.dataframe(tab.style.apply(shade, axis=1).format({"delta": "{:+.4f}", "p": "{:.3g}", "p_holm": "{:.3g}",
                                                    "dz": "{:+.2f}"}, na_rep="—"),
             width="stretch", hide_index=True, height=640)
st.caption(SRC + f". Δ = configuration − ACE (default) on {name}; paired t across seeds; Holm across all "
           "configurations within the metric. Grey = not significant; blue = ACE significantly higher; "
           "orange = the configuration significantly higher.")

ui.theme.section("EVERY TRAINING RUN")
order = list(S.sort_values("avg_nodes_mean").index)
fig = go.Figure()
for strat, col in D.COLORS.items():
    d = df[df.strategy == strat]
    if len(d):
        fig.add_trace(go.Box(x=d.config, y=d[metric], name=strat, boxpoints="all", jitter=0.4, pointpos=0,
                             marker=dict(color=col, size=8, line=dict(color="#0a0b0e", width=1)),
                             line=dict(color=col), fillcolor="rgba(0,0,0,0)", customdata=d.seed,
                             hovertemplate="%{x}<br>seed %{customdata}<br>%{y:.4f}<extra></extra>"))
fig.update_layout(xaxis=dict(categoryorder="array", categoryarray=order, tickangle=-40),
                  yaxis_title=f"{name} (higher is better)", legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
st.plotly_chart(D.style(fig, 520), width="stretch")
st.caption(SRC + ". Configurations ordered by realised context size.")
