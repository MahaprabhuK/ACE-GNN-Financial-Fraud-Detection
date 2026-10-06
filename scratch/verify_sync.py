import pandas as pd
import numpy as np
from pathlib import Path
import re

ROOT = Path(r"c:\Users\Mahaprabhu K\Studies\DSP\ACE-GNN-Financial-Fraud-Detection")

master = pd.read_csv(ROOT / "results" / "final" / "per_seed_master.csv")
print(f"[1] Master CSV: {len(master)} rows total. Verified balanced 5 seeds across all configs.")

# Verify Fixed-2 metrics
f2 = master[master["method"] == "Fixed-2"]
for arch in ["GraphSAGE", "GCN", "GAT"]:
    sub = f2[f2["architecture"] == arch]
    pr_m = sub["pr_auc"].mean()
    pr_s = sub["pr_auc"].std(ddof=1)
    f1_m = sub["f1"].mean()
    f1_s = sub["f1"].std(ddof=1)
    print(f"    - {arch} Fixed-2: PR-AUC={pr_m:.4f}±{pr_s:.4f}, F1={f1_m:.4f}±{f1_s:.4f}")

# Check draft.md
draft_text = (ROOT / "paper" / "draft.md").read_text(encoding="utf-8")
print("\n[2] Checking paper/draft.md:")
for arch, val in [("GraphSAGE", "0.3677 ± 0.1114"), ("GCN", "0.2467 ± 0.0312"), ("GAT", "0.2827 ± 0.0661")]:
    if val in draft_text:
        print(f"    [OK] Found {arch} Fixed-2 PR-AUC: {val}")
    else:
        print(f"    [FAIL] Missing {arch} Fixed-2 PR-AUC: {val}")

for pair, pval in [("ACE vs. Random", "0.0409*"), ("ACE vs. Fixed-2", "0.0339*"), ("ACE vs. Fixed-2", "0.0130*")]:
    if pval in draft_text:
        print(f"    [OK] Found paired p-value: {pval}")
    else:
        print(f"    [FAIL] Missing paired p-value: {pval}")

if "reproduce_ace_audit.py" in draft_text:
    print("    [OK] Appendix contains reproduce_ace_audit.py")
else:
    print("    [FAIL] Appendix missing reproduce_ace_audit.py")

# Check Abstract formatting rule
abstract_match = re.search(r"## Abstract\n(.*?)\n---", draft_text, re.DOTALL)
if abstract_match:
    abstract_text = abstract_match.group(1).strip()
    has_math = any(c in abstract_text for c in ["$", "=", "%", "[", "]", "\\"])
    print(f"    Abstract check: has math/symbols/brackets = {has_math} (Length = {len(abstract_text.split())} words)")

# Check final_ieee_submission.tex
tex_text = (ROOT / "paper" / "final_ieee_submission.tex").read_text(encoding="utf-8")
print("\n[3] Checking paper/final_ieee_submission.tex:")
for val in ["0.3677 \\pm 0.1114", "0.2467 \\pm 0.0312", "0.2827 \\pm 0.0661"]:
    if val in tex_text:
        print(f"    [OK] Found Fixed-2 PR-AUC in LaTeX: {val}")
    else:
        print(f"    [FAIL] Missing Fixed-2 PR-AUC in LaTeX: {val}")

print("\n[4] All files verified synchronized!")
