"""
Cross-check numbers in the paper sources against result files.

    python scripts/check_paper_numbers.py                 # both papers, report to results/focused/PAPER_NUMBER_CHECK.md
    python scripts/check_paper_numbers.py --strict        # exit 1 if anything fails

Two checks:
  1. Macro freshness (routing paper): every \\newcommand in paper/generated/routing_numbers.tex is recomputed from
     the CSVs by scripts/make_routing_numbers.py and must match exactly (catches stale or hand-edited numbers).
  2. Literal scan (every paper): each decimal number printed in the .tex (after expanding \\input files; comments,
     citations and labels removed) must equal, at its printed precision, some value in a result file under
     results/focused, results/final or results/v2 (also checked as a percentage). Unmatched numbers are listed
     with context; they are either derived quantities that need a manual check or errors.
"""
import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.stdout.reconfigure(encoding="utf-8")
sys.path.insert(0, str(ROOT / "scripts"))
PAPERS = [ROOT / "paper" / "ace_routing_ieee.tex", ROOT / "paper" / "final_ieee_submission.tex"]
POOL_DIRS = [ROOT / "results" / "focused", ROOT / "results" / "final", ROOT / "results" / "v2"]
NUM = re.compile(r"(?<![\w.\\])[-+−]?\d+\.\d+")


def expand(tex_path):
    t = tex_path.read_text(encoding="utf-8")
    for m in re.finditer(r"\\input\{([^}]*)\}", t):
        f = tex_path.parent / (m.group(1) + ("" if m.group(1).endswith(".tex") else ".tex"))
        if f.exists():
            t = t.replace(m.group(0), expand(f))
    return t


def clean(t):
    t = re.sub(r"(?<!\\)%.*", "", t)                                   # comments
    t = re.sub(r"\\(cite|label|ref|includegraphics|input|url|eqref)(\[[^\]]*\])?\{[^}]*\}", "", t)
    t = re.sub(r"\\begin\{thebibliography\}.*?\\end\{thebibliography\}", "", t, flags=re.S)
    t = re.sub(r"\\(setlength|vspace|hspace|resizebox|scalebox|columnwidth|linewidth)[^\n]*", "", t)
    t = re.sub(r"\[(width|height|scale)=[^\]]*\]", "", t)
    return t


def pool():
    vals = []
    for d in POOL_DIRS:
        for f in d.rglob("*.csv"):
            try:
                df = pd.read_csv(f)
            except Exception:
                continue
            for c in df.columns:
                v = pd.to_numeric(df[c], errors="coerce").dropna().to_numpy(float)
                vals.append(v)
                # "0.4654 ± 0.0383"-style strings
                if df[c].dtype == object:
                    for s in df[c].dropna().astype(str):
                        vals.append(np.array([float(x) for x in re.findall(r"-?\d+\.\d+", s)] or [np.nan]))
        for f in d.rglob("*.json"):
            try:
                txt = f.read_text(encoding="utf-8")
            except Exception:
                continue
            vals.append(np.array([float(x) for x in re.findall(r"-?\d+\.\d+(?:[eE][-+]?\d+)?", txt)] or [np.nan]))
    v = np.concatenate(vals)
    v = v[np.isfinite(v)]
    return np.unique(np.concatenate([v, v * 100, np.abs(v), np.abs(v) * 100]))


def literal_scan(tex, P):
    t = clean(expand(tex))
    out = []
    for m in NUM.finditer(t):
        s = m.group(0).replace("−", "-")
        dec = len(s.split(".")[1])
        x = float(s)
        tol = 0.5 * 10 ** (-dec) + 1e-12
        ok = bool(np.any(np.abs(P - abs(x)) <= tol))
        ctx = " ".join(t[max(0, m.start() - 70):m.end() + 40].split())
        out.append(dict(number=s, matched=ok, context=ctx))
    return pd.DataFrame(out)


def macro_freshness():
    gen = ROOT / "paper" / "generated" / "routing_numbers.tex"
    if not gen.exists():
        return None
    import make_routing_numbers as M
    want = M.build_macros()
    have = dict(re.findall(r"\\newcommand\{\\(\w+)\}\{(.*)\}\s*$", gen.read_text(encoding="utf-8"), flags=re.M))
    rows = [dict(macro=k, in_tex=have.get(k), recomputed=v, ok=have.get(k) == v) for k, v in want.items()]
    rows += [dict(macro=k, in_tex=v, recomputed=None, ok=False) for k, v in have.items() if k not in want]
    return pd.DataFrame(rows)


def cascade_freshness():
    """Re-run the generator of the cascade paper's tables into a temp dir and diff with the committed file."""
    import importlib
    import tempfile
    sys.path.insert(0, str(ROOT))
    gen = ROOT / "paper" / "generated" / "tables.tex"
    if not gen.exists():
        return None
    mod = importlib.import_module("src.evaluation.run_v2_confirm_analysis")
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for sub in ("cv", "paper/generated", "paper/figures"):
            (d / sub).mkdir(parents=True)
        mod.CV, mod.PAPER = d / "cv", d / "paper"
        argv, sys.argv = sys.argv, ["run_v2_confirm_analysis.py"]
        try:
            mod.main()
        finally:
            sys.argv = argv
        fresh = (d / "paper" / "generated" / "tables.tex").read_text(encoding="utf-8")
    return fresh == gen.read_text(encoding="utf-8")


def latex_lint(tex):
    """Undefined-reference checks that a LaTeX run would report: cites vs bibliography, refs vs labels, inputs."""
    raw = tex.read_text(encoding="utf-8")
    t = re.sub(r"(?<!\\)%.*", "", expand(tex))
    cites = {k.strip() for m in re.finditer(r"\\cite[pt]?\{([^}]*)\}", t) for k in m.group(1).split(",")}
    bibitems = re.findall(r"\\bibitem\{([^}]*)\}", t)
    m = re.search(r"\\bibliography\{([^}]*)\}", t)
    if m:
        for b in m.group(1).split(","):
            f = tex.parent / (b.strip() + ".bib")
            if f.exists():
                bibitems += re.findall(r"@\w+\{([^,]+),", f.read_text(encoding="utf-8"))
    dups = sorted({k for k in bibitems if bibitems.count(k) > 1})
    bibitems = set(bibitems)
    refs = set(re.findall(r"\\(?:ref|eqref|autoref)\{([^}]*)\}", t))
    labels = set(re.findall(r"\\label\{([^}]*)\}", t))
    inputs = [x for x in re.findall(r"\\input\{([^}]*)\}", raw)
              if not (tex.parent / (x if x.endswith(".tex") else x + ".tex")).exists()]
    graphics = [x for x in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]*)\}", t)
                if not (tex.parent / x).exists()]
    # capitalised commands used in the body must be defined by \newcommand (generated files) or be IEEEtran's
    body = re.sub(r"(?<!\\)%.*", "", raw)
    used = set(re.findall(r"\\([A-Z][A-Za-z]+)", body))
    defined = set(re.findall(r"\\newcommand\{\\(\w+)\}", t))
    standard = {"Delta", "Gamma", "Lambda", "Omega", "Phi", "Pi", "Psi", "Sigma", "Theta", "Upsilon", "Xi",
                "State", "If", "ElsIf", "Else", "EndIf", "For", "ForAll", "EndFor", "While", "EndWhile", "Require",
                "Ensure", "Return", "Comment", "Function", "EndFunction", "Procedure", "EndProcedure", "Call",
                "LaTeX", "TeX", "Huge", "Large", "LARGE"}
    undefined_macros = sorted(u for u in used - defined - standard if not u.startswith("IEEE"))
    return dict(undefined_macros=undefined_macros,
                undefined_citations=sorted(cites - bibitems), uncited_bib_entries=sorted(bibitems - cites),
                duplicate_bib_entries=dups, undefined_refs=sorted(refs - labels), missing_inputs=inputs,
                missing_graphics=graphics)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--strict", action="store_true")
    a = ap.parse_args()
    P = pool()
    lines = ["# Paper number check", "", f"Value pool: {len(P):,} distinct numbers from "
             + ", ".join(d.relative_to(ROOT).as_posix() for d in POOL_DIRS) + ".", ""]
    fail = False
    F = macro_freshness()
    if F is not None:
        bad = F[~F.ok]
        lines += ["## Routing paper macros (recomputed from CSVs)", "",
                  f"{len(F) - len(bad)}/{len(F)} macros match their recomputed value.", ""]
        if len(bad):
            fail = True
            lines += [bad.to_markdown(index=False), ""]
    C = cascade_freshness()
    if C is not None:
        lines += ["## Cascade paper tables (paper/generated/tables.tex)", "",
                  "Regenerated from the saved predictions by src/evaluation/run_v2_confirm_analysis.py into a temp "
                  "directory: " + ("**identical** to the file the paper inputs." if C else "**DIFFERS**: the paper's "
                                   "tables are stale or were edited by hand."), ""]
        fail |= not C
    for tex in PAPERS:
        if not tex.exists():
            continue
        Lint = latex_lint(tex)
        bad = {k: v for k, v in Lint.items() if v}
        lines += [f"## LaTeX lint: {tex.relative_to(ROOT).as_posix()}", "",
                  ("No undefined citations, references, inputs or graphics." if not bad else
                   "\n".join(f"- **{k}**: {', '.join(v)}" for k, v in bad.items())), ""]
        fail |= bool(bad)
        S = literal_scan(tex, P)
        un = S[~S.matched]
        lines += [f"## {tex.relative_to(ROOT).as_posix()}", "",
                  f"{int(S.matched.sum())}/{len(S)} printed decimal numbers match a value in the result files.", ""]
        if len(un):
            lines += ["Unmatched (derived quantities to check by hand, or errors):", "",
                      un[["number", "context"]].to_markdown(index=False), ""]
            if tex.name == "ace_routing_ieee.tex":
                fail = True
    out = ROOT / "results" / "focused" / "PAPER_NUMBER_CHECK.md"
    out.write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:12]))
    print(f"... full report: {out.relative_to(ROOT).as_posix()}")
    if a.strict and fail:
        sys.exit(1)


if __name__ == "__main__":
    main()
