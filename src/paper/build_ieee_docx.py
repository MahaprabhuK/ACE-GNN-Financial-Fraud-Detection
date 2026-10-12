"""
Build the IEEE conference paper as a Word document on top of the IEEE A4 template.

    python src/paper/make_figures.py          # figures first
    python src/paper/build_ieee_docx.py       # -> paper/ACE_Cascade_IEEE.docx

The template (paper/template/conference-template-a4.docx, Strict OOXML) supplies styles,
numbering (I/II headings, A/B subheadings, Fig./TABLE captions, [n] references), page setup
and footer. Only the body of word/document.xml is regenerated. All numbers come from
results/v2/cv/*_per_seed.csv, so the paper cannot drift from the experiments.

Inline markup in body strings:
  {i|text} italic   {b|text} bold   {sub|x} subscript   {sup|x} superscript
  {ref|fig:key} / {ref|tab:key} -> "Fig. 2" / "Table III"     [@k1,@k2] -> [1], [2]
"""
import re
import shutil
import struct
import sys
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluation.run_v2_confirm_analysis import contrasts, holm  # noqa: E402

TEMPLATE = ROOT / "paper" / "template" / "conference-template-a4.docx"
OUT = ROOT / "paper" / "ACE_Cascade_IEEE.docx"
FIG = ROOT / "paper" / "figures"
CV = ROOT / "results" / "v2" / "cv"
COL_PT = 243.0                      # A4 two-column width with the template's margins

A_NS = "http://purl.oclc.org/ooxml/drawingml/main"
PIC_NS = "http://purl.oclc.org/ooxml/drawingml/picture"
IMG_REL = "http://purl.oclc.org/ooxml/officeDocument/relationships/image"

# ----------------------------------------------------------------------------- numbers
conf = pd.read_csv(CV / "confirm_per_seed.csv")
expl = pd.read_csv(CV / "explore_per_seed.csv")
hold = pd.read_csv(CV / "holdout_per_seed.csv")


def agg(df):
    fm = df if df.fold.nunique() == 1 else df.groupby(["fold", "policy"]).mean(numeric_only=True).reset_index()
    return fm.groupby("policy").agg(pr=("pr_auc", "mean"), sd=("pr_auc", "std"), roc=("roc_auc", "mean"),
                                    p100=("p_at_100", "mean"), nodes=("nodes", "mean"), gnn=("gnn_frac", "mean"))


CA, EA, HA = agg(conf), agg(expl), agg(hold)
H = contrasts(conf, [("casc_ace", "mlp"), ("casc_ace", "best_existing"), ("casc_ace", "casc_mlp")])
H["holm"] = holm(H.p.values)
SEC = contrasts(conf, [("casc_ace", "casc_random"), ("ace", "fixed3"), ("ace", "random_matched")], one_sided=False)
EXP_C = contrasts(expl, [("ace", "fixed3"), ("casc_ace", "casc_mlp")], one_sided=False)
HOLD_C = contrasts(hold, [("casc_ace", "casc_mlp")], one_sided=False)
FOLDPR = conf.groupby(["fold", "policy"]).pr_auc.mean().unstack()

r1, r2, r3 = H.iloc[0], H.iloc[1], H.iloc[2]
assert r1.holm < 0.05 and r1.fold_wins >= 4, "text below assumes H1 confirmed"
assert not (r2.holm < 0.05 and r2.fold_wins >= 4) and not (r3.holm < 0.05 and r3.fold_wins >= 4)
assert (FOLDPR.casc_ace > FOLDPR.mlp).all(), "text claims cascade > MLP in every fold"
assert FOLDPR.loc[3, "casc_ace"] < FOLDPR.loc[3, "best_existing"]


def f3(x):
    return f"{x:.3f}"


def sgn(x):
    return f"{x:+.3f}".replace("-", "−")


def pfmt(p):
    return "< 0.001" if p < 0.001 else f"= {p:.3f}" if p < 0.1 else f"= {p:.2f}"


N = dict(casc=f3(CA.loc["casc_ace"].pr), mlp=f3(CA.loc["mlp"].pr), best=f3(CA.loc["best_existing"].pr),
         fix3=f3(CA.loc["fixed3"].pr), cnodes=f"{CA.loc['casc_ace'].nodes:.2f}",
         bnodes=f"{CA.loc['best_existing'].nodes:.2f}", f3nodes=f"{CA.loc['fixed3'].nodes:.2f}",
         gnnpct=f"{100 * CA.loc['casc_ace'].gnn:.0f}", gap_mlp_f3=f"{CA.loc['fixed3'].pr - CA.loc['mlp'].pr:.2f}",
         h1d=sgn(r1["diff"]), h1p=f"{r1.holm:.3f}", h1u=f"{r1.unit_wins}/{r1.n_units}",
         h2lo=sgn(r2.ci_lo), h2hi=sgn(r2.ci_hi), h3d=sgn(r3["diff"]), h3f=f"{r3.fold_wins}",
         cr=sgn(SEC.iloc[0]["diff"]), crp=f"{SEC.iloc[0].p:.2f}", af3=f"{-SEC.iloc[1]['diff']:.3f}",
         af3p=f"{SEC.iloc[1].p:.2f}", e_cm=sgn(EXP_C.iloc[1]["diff"]), h_cm=f"{HOLD_C.iloc[0]['diff']:.3f}",
         h_cmw=f"{HOLD_C.iloc[0].unit_wins}/{HOLD_C.iloc[0].n_units}", e_af3w=f"{EXP_C.iloc[0].fold_wins}")

# ----------------------------------------------------------------------------- references
BIB = {
    "kipf": "T. N. Kipf and M. Welling, \"Semi-supervised classification with graph convolutional networks,\" in {i|Proc. Int. Conf. Learn. Represent. (ICLR)}, 2017.",
    "hamilton": "W. L. Hamilton, R. Ying, and J. Leskovec, \"Inductive representation learning on large graphs,\" in {i|Adv. Neural Inf. Process. Syst. 30 (NIPS)}, 2017.",
    "velickovic": "P. Veličković et al., \"Graph attention networks,\" in {i|Proc. Int. Conf. Learn. Represent. (ICLR)}, 2018.",
    "weber": "M. Weber et al., \"Anti-money laundering in bitcoin: Experimenting with graph convolutional networks for financial forensics,\" in {i|KDD '19 Workshop on Anomaly Detection in Finance}, 2019, arXiv:1908.02591.",
    "dou": "Y. Dou et al., \"Enhancing graph neural network-based fraud detectors against camouflaged fraudsters,\" in {i|Proc. 29th ACM Int. Conf. Inf. Knowl. Manage. (CIKM)}, 2020, pp. 315–324.",
    "liu2021": "Y. Liu et al., \"Pick and choose: A GNN-based imbalanced learning approach for fraud detection,\" in {i|Proc. Web Conf. (WWW)}, 2021, pp. 3168–3177.",
    "liu2020": "Z. Liu et al., \"Alleviating the inconsistency problem of applying graph neural network to fraud detection,\" in {i|Proc. 43rd Int. ACM SIGIR Conf. Res. Develop. Inf. Retr.}, 2020, pp. 1569–1572.",
    "dgraph": "X. Huang et al., \"DGraph: A large-scale financial dataset for graph anomaly detection,\" in {i|Adv. Neural Inf. Process. Syst. 35 (NeurIPS)}, 2022, pp. 22765–22777.",
    "wang": "J. Wang, S. Zhang, Y. Xiao, and R. Song, \"A review on graph neural network methods in financial applications,\" {i|J. Data Sci.}, vol. 20, no. 2, pp. 111–134, 2022.",
    "geniepath": "Z. Liu et al., \"GeniePath: Graph neural networks with adaptive receptive paths,\" in {i|Proc. AAAI Conf. Artif. Intell.}, vol. 33, 2019, pp. 4424–4431.",
    "star": "X. Ma et al., \"Improving graph neural networks with structural adaptive receptive fields,\" in {i|Proc. Web Conf. (WWW)}, 2021, pp. 2438–2447.",
    "grarf": "X. Ma et al., \"Learning discrete adaptive receptive fields for graph convolutional networks,\" {i|Sci. China Inf. Sci.}, vol. 66, no. 12, Art. no. 222101, 2023.",
    "adrp": "H. Gao et al., \"Adaptive receptive field graph neural networks,\" {i|Neural Netw.}, vol. 190, Art. no. 107658, 2025.",
    "clustergcn": "W.-L. Chiang et al., \"Cluster-GCN: An efficient algorithm for training deep and large graph convolutional networks,\" in {i|Proc. 25th ACM SIGKDD Int. Conf. Knowl. Discov. Data Min.}, 2019, pp. 257–266.",
    "saint": "H. Zeng et al., \"GraphSAINT: Graph sampling based inductive learning method,\" in {i|Proc. Int. Conf. Learn. Represent. (ICLR)}, 2020.",
    "viola": "P. Viola and M. Jones, \"Rapid object detection using a boosted cascade of simple features,\" in {i|Proc. IEEE Comput. Soc. Conf. Comput. Vis. Pattern Recognit. (CVPR)}, vol. 1, 2001, pp. I-511–I-518.",
}
CITE_ORDER = []
LABELS = {}       # "fig:x" -> "Fig. 1", "tab:x" -> "Table I"
ROMAN = ["I", "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X"]

# ----------------------------------------------------------------------------- XML helpers


def run(text, i=False, b=False, va=None, font=None, sz=None):
    rpr = ""
    if font:
        rpr += f'<w:rFonts w:ascii="{font}" w:hAnsi="{font}" w:cs="{font}"/>'
    if b:
        rpr += "<w:b/><w:bCs/>"
    if i:
        rpr += "<w:i/><w:iCs/>"
    if sz:
        rpr += f'<w:sz w:val="{sz}"/><w:szCs w:val="{sz}"/>'
    if va:
        rpr += f'<w:vertAlign w:val="{va}"/>'
    rpr = f"<w:rPr>{rpr}</w:rPr>" if rpr else ""
    return f'<w:r>{rpr}<w:t xml:space="preserve">{escape(text)}</w:t></w:r>'


TOKEN = re.compile(r"\{(i|b|sub|sup|ref)\|([^}]*)\}|\[@([^\]]+)\]")


def rich(s, **kw):
    """Inline markup -> runs."""
    out, pos = [], 0
    for m in TOKEN.finditer(s):
        if m.start() > pos:
            out.append(run(s[pos:m.start()], **kw))
        kind, val, cites = m.group(1), m.group(2), m.group(3)
        if cites:
            nums = []
            for k in cites.split(","):
                k = k.strip().lstrip("@")
                assert k in BIB, f"unknown citation {k}"
                if k not in CITE_ORDER:
                    CITE_ORDER.append(k)
                nums.append(f"[{CITE_ORDER.index(k) + 1}]")
            out.append(run(", ".join(nums), **kw))
        elif kind == "ref":
            out.append(run(LABELS[val], **kw))
        elif kind in ("sub", "sup"):
            out.append(run(val, va="subscript" if kind == "sub" else "superscript", **kw))
        else:
            out.append(run(val, i=(kind == "i") or kw.get("i", False), b=(kind == "b") or kw.get("b", False),
                           **{k: v for k, v in kw.items() if k not in ("i", "b")}))
        pos = m.end()
    if pos < len(s):
        out.append(run(s[pos:], **kw))
    return "".join(out)


def para(style, content, ppr_extra=""):
    st = f'<w:pStyle w:val="{style}"/>' if style else ""
    return f"<w:p><w:pPr>{st}{ppr_extra}</w:pPr>{content}</w:p>"


def body(s):
    return para("BodyText", rich(s))


def h1(s):
    return para("Heading1", run(s))


def h2(s):
    return para("Heading2", run(s))


def bullet(s):
    return para("bulletlist", rich(s))


# --- OMML (math) ------------------------------------------------------------------------
def mr(t, plain=False):
    sty = '<m:rPr><m:sty m:val="p"/></m:rPr>' if plain else ""
    return f'{"<m:r>"}{sty}<w:rPr><w:rFonts w:ascii="Cambria Math" w:hAnsi="Cambria Math"/></w:rPr><m:t xml:space="preserve">{escape(t)}</m:t></m:r>'


def msub(base, s):
    return f"<m:sSub><m:e>{base}</m:e><m:sub>{s}</m:sub></m:sSub>"


def mfrac(n, d):
    return f"<m:f><m:num>{n}</m:num><m:den>{d}</m:den></m:f>"


def mparen(x, beg="(", end=")"):
    return f'<m:d><m:dPr><m:begChr m:val="{beg}"/><m:endChr m:val="{end}"/></m:dPr><m:e>{x}</m:e></m:d>'


def mcases(rows):
    arr = "".join(f"<m:e>{r}</m:e>" for r in rows)
    return f'<m:d><m:dPr><m:begChr m:val="{{"/><m:endChr m:val=""/></m:dPr><m:e><m:eqArr>{arr}</m:eqArr></m:e></m:d>'


def msum(sub, e, sup=None):
    hide = "" if sup else '<m:supHide m:val="1"/>'
    return (f'<m:nary><m:naryPr><m:chr m:val="∑"/><m:limLoc m:val="undOvr"/>{hide}</m:naryPr>'
            f"<m:sub>{sub}</m:sub><m:sup>{sup or ''}</m:sup><m:e>{e}</m:e></m:nary>")


def mfunc(name, arg):
    return f"<m:func><m:fName>{mr(name, plain=True)}</m:fName><m:e>{arg}</m:e></m:func>"


def msqrt(x):
    return f'<m:rad><m:radPr><m:degHide m:val="1"/></m:radPr><m:deg/><m:e>{x}</m:e></m:rad>'


def mbar(x):
    return f'<m:bar><m:barPr><m:pos m:val="top"/></m:barPr><m:e>{x}</m:e></m:bar>'


EQN = [0]


def equation(omml):
    EQN[0] += 1
    tabs = ('<w:tabs><w:tab w:val="clear" w:pos="126pt"/><w:tab w:val="clear" w:pos="252pt"/>'
            f'<w:tab w:val="center" w:pos="{COL_PT / 2:.1f}pt"/><w:tab w:val="end" w:pos="{COL_PT:.1f}pt"/></w:tabs>')
    return (f'<w:p><w:pPr><w:pStyle w:val="equation"/>{tabs}</w:pPr><w:r><w:tab/></w:r>'
            f"<m:oMath>{omml}</m:oMath><w:r><w:tab/></w:r>{run(f'({EQN[0]})')}</w:p>")


# --- figures and tables -----------------------------------------------------------------
MEDIA = []        # (rid, filename, bytes)


def png_size(path):
    with open(path, "rb") as fh:
        head = fh.read(24)
    return struct.unpack(">II", head[16:24])


def figure(key, path, caption, width_pt=COL_PT):
    n = len(MEDIA) + 1
    rid = f"rIdImg{n}"
    MEDIA.append((rid, f"image{n}.png", Path(path).read_bytes()))
    w, h = png_size(path)
    cx = int(width_pt * 12700)
    cy = int(cx * h / w)
    drawing = (
        f'<w:drawing><wp:inline distT="0" distB="0" distL="0" distR="0"><wp:extent cx="{cx}" cy="{cy}"/>'
        f'<wp:docPr id="{n}" name="Figure {n}"/><wp:cNvGraphicFramePr>'
        f'<a:graphicFrameLocks xmlns:a="{A_NS}" noChangeAspect="1"/></wp:cNvGraphicFramePr>'
        f'<a:graphic xmlns:a="{A_NS}"><a:graphicData uri="{PIC_NS}"><pic:pic xmlns:pic="{PIC_NS}">'
        f'<pic:nvPicPr><pic:cNvPr id="{n}" name="image{n}.png"/><pic:cNvPicPr/></pic:nvPicPr>'
        f'<pic:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></pic:blipFill>'
        f'<pic:spPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="{cx}" cy="{cy}"/></a:xfrm>'
        f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom></pic:spPr></pic:pic></a:graphicData></a:graphic>'
        f"</wp:inline></w:drawing>")
    img = para(None, f"<w:r>{drawing}</w:r>", '<w:keepNext/><w:spacing w:before="6pt" w:after="0pt"/><w:jc w:val="center"/>')
    return img + para("figurecaption", rich(caption))


def table(caption, header, rows, widths, align=None):
    assert abs(sum(widths) - COL_PT) < 6, sum(widths)
    align = align or (["start"] + ["center"] * (len(header) - 1))
    border = "".join(f'<w:{s} w:val="single" w:sz="4" w:space="0" w:color="auto"/>'
                     for s in ("top", "start", "bottom", "end", "insideH", "insideV"))
    grid = "".join(f'<w:gridCol w:w="{int(w * 20)}"/>' for w in widths)

    def cell(text, w, style, jc, head=False, keep=True):
        ppr = ("<w:keepNext/>" if keep else "") + f'<w:jc w:val="{jc}"/>'
        return (f'<w:tc><w:tcPr><w:tcW w:w="{w}pt" w:type="dxa"/><w:vAlign w:val="center"/></w:tcPr>'
                f'{para(style, rich(text, b=head) if head else rich(text), ppr)}</w:tc>')

    trs = ('<w:tr><w:trPr><w:cantSplit/><w:tblHeader/><w:jc w:val="center"/></w:trPr>'
           + "".join(cell(h, w, "tablecolhead", "center", True) for h, w in zip(header, widths)) + "</w:tr>")
    for k, r in enumerate(rows):
        keep = k < len(rows) - 1
        trs += ('<w:tr><w:trPr><w:cantSplit/><w:jc w:val="center"/></w:trPr>'
                + "".join(cell(str(c), w, "tablecopy", a, keep=keep) for c, w, a in zip(r, widths, align)) + "</w:tr>")
    tbl = (f'<w:tbl><w:tblPr><w:tblW w:w="{sum(widths):.1f}pt" w:type="dxa"/><w:jc w:val="center"/>'
           f'<w:tblBorders>{border}</w:tblBorders><w:tblLayout w:type="fixed"/>'
           f'<w:tblCellMar><w:start w:w="2pt" w:type="dxa"/><w:end w:w="2pt" w:type="dxa"/></w:tblCellMar>'
           f"</w:tblPr><w:tblGrid>{grid}</w:tblGrid>{trs}</w:tbl>")
    return para("tablehead", rich(caption), "<w:keepNext/>") + tbl + para(None, "", '<w:spacing w:before="0pt" w:after="4pt"/>')


def code(lines):
    ppr = ('<w:spacing w:before="0pt" w:after="0pt" w:line="8.5pt" w:lineRule="exact"/>'
           '<w:ind w:start="4pt"/><w:jc w:val="start"/>')
    return "".join(para(None, run(l if l else " ", font="Courier New", sz=14), ppr) for l in lines)


def label_all():
    figs = ["fig:arch", "fig:cost", "fig:folds"]
    tabs = ["tab:folds", "tab:confirm", "tab:hyp", "tab:secondary", "tab:explore", "tab:ckpt"]
    LABELS.update({k: f"Fig. {i + 1}" for i, k in enumerate(figs)})
    LABELS.update({k: f"Table {ROMAN[i]}" for i, k in enumerate(tabs)})


# ----------------------------------------------------------------------------- content
POL = {"mlp": "MLP (node only)", "bidir_paper_h1": "GNN, Fixed-1", "fixed3": "GNN, Fixed-3",
       "random_matched": "GNN, Random-matched", "ace": "GNN, ACE context", "best_existing": "Best GNN (val.)",
       "casc_mlp": "Cascade, MLP 2nd opinion", "casc_random": "Cascade, Random GNN", "casc_ace": "{b|ACE cascade (ours)}"}
ORDER = ["mlp", "bidir_paper_h1", "fixed3", "random_matched", "ace", "best_existing", "casc_mlp", "casc_random", "casc_ace"]


def summary_rows(A):
    return [[POL[p], f"{A.loc[p].pr:.3f} ± {A.loc[p].sd:.3f}", f"{A.loc[p].roc:.3f}", f"{A.loc[p].p100:.2f}",
             f"{A.loc[p].nodes:.2f}", f"{100 * A.loc[p].gnn:.0f}%"] for p in ORDER]


def ci_row(name, r, holm_p=None):
    row = [name, f"{sgn(r['diff'])} [{sgn(r.ci_lo)}, {sgn(r.ci_hi)}]", f"{r.fold_wins}/{r.n_folds}"]
    return row + [f"{r.p:.3f}" if holm_p is None else f"{holm_p:.3f}"]


def build_body():
    label_all()
    X = []
    # --- title and authors (template sections 1 and 2)
    X.append(para("papertitle", run("Escalate Only When Suspicious: Adaptive Context Escalation for "
                                    "Cost-Efficient GNN Fraud Detection")))
    authors = [("Mahaprabhu K", None, "mahaprabhu.k2024@vitstudent.ac.in"),
               ("Priyanka M", None, "priyanka.m2024@vitstudent.ac.in"),
               ("Karthikeyan S", None, "karthikeyan.s2024@vitstudent.ac.in"),
               ("Berlin M A", "(Under the guidance of)", "berlin.ma@vit.ac.in")]
    cells = ""
    for name, note, mail in authors:
        lines = [name] + ([note] if note else []) + ["School of Computer Science", "and Engineering",
                                                     "Vellore Institute of Technology", "Vellore, Tamilnadu, India"]
        rs = ""
        for j, ln in enumerate(lines):
            rs += run(ln, i=(j > 0), sz=18) + "<w:r><w:br/></w:r>"
        rs += run(mail, sz=15)
        cells += ('<w:tc><w:tcPr><w:tcW w:w="126.5pt" w:type="dxa"/></w:tcPr>'
                  + para("Author", rs, '<w:spacing w:before="0pt" w:after="0pt"/>') + "</w:tc>")
    nob = "".join(f'<w:{b} w:val="nil"/>' for b in ("top", "start", "bottom", "end", "insideH", "insideV"))
    X.append('<w:tbl><w:tblPr><w:tblW w:w="506pt" w:type="dxa"/><w:jc w:val="center"/>'
             f'<w:tblBorders>{nob}</w:tblBorders><w:tblLayout w:type="fixed"/></w:tblPr><w:tblGrid>'
             + '<w:gridCol w:w="2530"/>' * 4 + f'</w:tblGrid><w:tr>{cells}</w:tr></w:tbl>')
    X.append(para(None, "", '<w:spacing w:before="0pt" w:after="0pt"/>' + SECT_TITLE))

    # --- abstract and keywords
    abstract = (
        "Graph neural networks (GNNs) for transaction fraud detection usually extract a fixed {i|k}-hop "
        "neighbourhood for every transaction, so they pay the extraction cost even for the large majority of "
        "transactions that are clearly benign. When we re-evaluated an adaptive hop-routing approach on the "
        "Elliptic Bitcoin graph, we found that after fixing a checkpointing defect a node-only multilayer "
        f"perceptron (MLP) comes within about {N['gap_mlp_f3']} PR-AUC of fixed-depth GNNs. We therefore propose "
        "Adaptive Context Escalation (ACE), a two-stage cascade. An MLP scores every transaction, and only the "
        "transactions above a suspicion threshold fixed on validation data are rescored by a GraphSAGE model "
        "over a structurally routed 1-, 2- or 3-hop context. The two scores are fused through empirical CDFs "
        "fitted on validation data, so each transaction is scored on its own. We evaluated ACE with five-fold "
        "forward-chaining temporal cross-validation and tested three pre-registered hypotheses on seeds that "
        f"played no part in the design. The cascade beat the MLP in every fold (PR-AUC {N['casc']} vs. {N['mlp']}, "
        f"Holm {i_p('p')} = {N['h1p']}) and was statistically indistinguishable from the best validation-selected GNN "
        f"({N['best']}), while sending {N['gnnpct']}% of transactions to the GNN and processing {N['cnodes']} nodes "
        f"per transaction against {N['bnodes']} for that GNN. It did not significantly beat the best GNN, its "
        "lead over an MLP-only cascade was not significant, and the structural routing score did no better "
        "than random depth assignment.")
    X.append(para("Abstract", run("Abstract", i=True) + run("—") + rich(abstract)))
    X.append(para("Keywords", run("Keywords", i=True) + run("—") + run(
        "fraud detection, graph neural networks, cascade inference, temporal cross-validation, "
        "Elliptic dataset, reproducibility")))

    # --- I. Introduction
    X.append(h1("Introduction"))
    X.append(body(
        "Payment monitoring systems score transactions as they arrive, and an alert queue is only useful if "
        "the suspicious cases rise to the top. Graph neural networks (GNNs) [@kipf,@hamilton,@velickovic] can "
        "use the payment graph around each transaction. On the Elliptic Bitcoin benchmark, GCNs beat logistic "
        "regression but a random forest on the node features was best [@weber]. The catch is cost. Every GNN prediction needs "
        "a neighbourhood subgraph, and a fixed {i|k}-hop extraction pays for it on every transaction, although "
        "most of them are benign."))
    X.append(body(
        "This work started as a study of structural hop routing: a closed-form score that gives each "
        "transaction a 1-, 2- or 3-hop context before the GNN runs. Re-running that study exposed three "
        "problems. The training scripts stored a reference to the live model weights instead of a copy, so "
        "every reported \"best\" checkpoint was really the last epoch; fixing it moved PR-AUC by 0.02 to 0.09 for "
        "every model. With the fix in place, a node-only MLP was as accurate as every fixed-depth GNN on the "
        "standard test split. And differences that looked large on that single split shrank under temporal "
        "cross-validation."))
    X.append(body(
        "These results changed the question. Instead of choosing how many hops each transaction should get, "
        "we choose which transactions should get graph context at all. The contributions of this paper are:"))
    X.append(bullet(
        "Adaptive Context Escalation (ACE), a two-stage cascade in which an MLP screens all transactions and "
        "a mixed-depth GNN rescores only those above a validation-calibrated suspicion threshold. Thresholds "
        "and score maps are fixed on validation data, so the method can run on a stream."))
    X.append(bullet(
        "An evaluation protocol for Elliptic with deep-copied checkpoints, deterministic GPU training, five-fold "
        "forward-chaining cross-validation, validation-only model selection and a pre-registered confirmation "
        "on unused seeds."))
    X.append(bullet(
        "Controlled comparisons that separate the effect of graph context from plain ensembling, using a "
        "cascade whose second opinion is another MLP, and from depth mixing, using random depth assignment "
        "with ACE's proportions."))
    X.append(bullet(
        "Audit findings relevant to other Elliptic studies: the checkpoint defect, GPU non-determinism as large "
        "as the spread between seeds, and a gain from reverse edges that depends on future transactions."))
    X.append(body(
        "Section II reviews related work, Section III describes the method and Section IV reports and discusses "
        "the experiments. Section V concludes, and sample code for the cascade follows the references."))

    # --- II. Related work
    X.append(h1("Related Work"))
    X.append(h2("Graph Neural Networks for Financial Crime"))
    X.append(body(
        "Weber et al. [@weber] released the Elliptic dataset and compared graph convolutional networks with "
        "random forests and logistic regression on it. Later fraud models target specific weaknesses of plain "
        "message passing: CARE-GNN [@dou] filters camouflaged neighbours, PC-GNN [@liu2021] rebalances rare "
        "fraud labels during sampling, and GraphConsis [@liu2020] handles inconsistent relations. DGraph "
        "[@dgraph] provides a larger financial anomaly graph, and Wang et al. [@wang] survey GNN methods in "
        "finance. These detectors choose which neighbours to aggregate within a fixed number of layers; none "
        "of them decides how many hops of context to extract."))
    X.append(h2("Adaptive Receptive Fields and Sampling"))
    X.append(body(
        "Another line of work learns how far each node should aggregate. GeniePath [@geniepath] uses gated "
        "adaptive paths, STAR-GNN [@star] adapts the receptive field from subgraph structure, GRARF [@grarf] "
        "selects multi-hop neighbours with reinforcement learning, and ADRP-GNN [@adrp] uses a meta-learner to "
        "set each node's receptive field over multi-hop convolutions. In each case the decision is made "
        "inside the network. Sampling schemes such as Cluster-GCN [@clustergcn] and GraphSAINT [@saint] make "
        "training on large graphs feasible, but they do not reduce the cost of answering one query at "
        "inference time."))
    X.append(h2("Cascades and Selective Computation"))
    X.append(body(
        "Running a cheap model on everything and an expensive one only where it is needed goes back at least "
        "to the boosted detection cascade of Viola and Jones [@viola]. We apply the idea to graph context. "
        "Compared with the adaptive-receptive-field methods above, the decision moves earlier: ACE decides "
        "whether a transaction gets a subgraph at all, before any extraction happens."))

    # --- III. Methodology
    X.append(h1("Methodology"))
    X.append(body(
        "{ref|fig:arch} shows the pipeline. Stage 1 is a node-only MLP that scores every transaction. A "
        "suspicion gate passes roughly the top tenth of those scores to Stage 2, where a GraphSAGE model reads "
        "a structurally routed context subgraph. The two scores are then fused into one ranking."))
    X.append(figure("fig:arch", FIG / "ace_cascade_architecture.png",
                    "ACE architecture. Every transaction is scored by the MLP; only those above the validation "
                    "threshold τ{sub|f} reach the GNN, which reads a 1-, 2- or 3-hop context chosen by the "
                    "structural router."))
    X.append(h2("Transaction Graph and Data"))
    X.append(body(
        "We model payments as a directed temporal graph {i|G} = ({i|V}, {i|E}), where an edge {i|u} → {i|v} "
        "means that transaction {i|v} spends an output of {i|u}. The Elliptic graph [@weber] has 203,769 "
        "transactions, 234,355 edges and 49 time steps, and every edge joins two transactions in the same "
        "step. Of the 46,564 labelled transactions, 4,545 are illicit. Each node has 165 features: 93 describe "
        "the transaction itself and 72 aggregate statistics of its one-hop neighbours. Predecessors exist "
        "before {i|v} is scored, so a model that reads only predecessors is causal; a model that reads "
        "successors is not."))
    X.append(h2("Stage 1: Node-Only Screening"))
    X.append(body(
        "The screening model is a two-layer MLP with 64 hidden units that sees only the feature vector "
        "{i|x}{sub|v}. Illicit labels are rare, so the cross-entropy loss weights class {i|c} by"))
    X.append(equation(msub(mr("w"), mr("c")) + mr("=") + mfrac(mr("n"), mr("2") + msub(mr("n"), mr("c")))))
    X.append(para("BodyText", rich("where {i|n} is the number of training transactions and {i|n}{sub|c} the "
                                   "number in class {i|c}."), '<w:ind w:firstLine="0pt"/>'))
    X.append(h2("Structural Context Router"))
    X.append(body("For an escalated transaction the router first caps the degree, {i|x}({i|v}) = "
                  "min(deg({i|v})/10, 1), and then computes the structural score"))
    X.append(equation(
        mr("C") + mparen(mr("v")) + mr("=0.70") + mparen(mr("1−x") + mparen(mr("v"))) + mr("+0.30") + mparen(
            mr("1−ρ") + mparen(mr("v")))))
    X.append(para("BodyText", rich(
        "where ρ({i|v}) is the density of the subgraph induced by the temporal one-hop neighbours of {i|v}. "
        "With thresholds {i|T}{sub|1} = 0.86 and {i|T}{sub|2} = 0.93, the 40th and 70th training percentiles, "
        "the hop depth is"), '<w:ind w:firstLine="0pt"/>'))
    X.append(equation(mr("h") + mparen(mr("v")) + mr("=") + mcases([
        mr("1,  ") + mr("C") + mparen(mr("v")) + mr("<") + msub(mr("T"), mr("1")),
        mr("2,  ") + msub(mr("T"), mr("1")) + mr("≤C") + mparen(mr("v")) + mr("<") + msub(mr("T"), mr("2")),
        mr("3,  ") + mr("otherwise", plain=True)])))
    X.append(para("BodyText", rich(
        "High-degree hubs therefore get a shallow context and sparse nodes a deeper one. The context keeps "
        "the ten highest-degree neighbours within {i|h}({i|v}) hops of {i|v}, restricted to its time step. "
        "Across all labelled nodes the routes split 26.1%, 34.1% and 39.8%. With a two-layer GNN a 3-hop "
        "route does not widen the receptive field; it changes which neighbours fill the ten slots."),
        '<w:ind w:firstLine="0pt"/>'))
    X.append(h2("Stage 2 and Score Fusion"))
    X.append(body(
        "Let {i|p}{sub|M}({i|v}) and {i|p}{sub|G}({i|v}) be the probabilities from the MLP and from a two-layer "
        "GraphSAGE [@hamilton] trained on routed contexts. Probabilities from two models are not on a common "
        "scale, so each is mapped through the empirical CDF of that model's validation scores, {i|F}{sub|M} and "
        "{i|F}{sub|G}. For an escalation fraction {i|f}, the gate threshold is the (1 − {i|f}) quantile of the "
        "validation MLP scores,"))
    X.append(equation(msub(mr("τ"), mr("f")) + mr("=") + msub(mr("Q"), mr("1−f")) + mparen(
        mr("{") + msub(mr("p"), mr("M")) + mparen(mr("u")) + mr(":u∈") + msub(mr("V"), mr("val", plain=True))
        + mr("}"))))
    X.append(para("BodyText", rich("and the final score is"), '<w:ind w:firstLine="0pt"/>'))
    X.append(equation(mr("s") + mparen(mr("v")) + mr("=") + mcases([
        mparen(mr("1−w")) + msub(mr("F"), mr("M")) + mparen(msub(mr("p"), mr("M"))) + mr("+w") + msub(mr("F"), mr("G"))
        + mparen(msub(mr("p"), mr("G"))) + mr(",  ") + msub(mr("p"), mr("M")) + mr("≥") + msub(mr("τ"), mr("f")),
        msub(mr("F"), mr("M")) + mparen(msub(mr("p"), mr("M"))) + mr(",  ") + mr("otherwise", plain=True)])))
    X.append(para("BodyText", rich(
        "Only escalated transactions need a subgraph and a GNN pass. Because τ{sub|f}, {i|F}{sub|M} and "
        "{i|F}{sub|G} come from validation data, each test transaction is scored independently. If scores "
        "drift in the test period, the realised escalation rate drifts with them."), '<w:ind w:firstLine="0pt"/>'))
    X.append(h2("Choosing f and w, and Measuring Cost"))
    X.append(body(
        "We choose ({i|f}, {i|w}) separately in every fold, on validation data only, from {i|f} ∈ {0.05, 0.1, "
        "0.2, 0.3, 0.4, 0.6, 0.8, 1} and {i|w} ∈ {0.25, 0.5, 0.75}. To favour cheap settings we take the "
        "smallest {i|f} whose mean validation PR-AUC is within 0.005 of the best one. Cost is the number of "
        "nodes processed per transaction,"))
    X.append(equation(mr("cost", plain=True) + mr("=1+") + mfrac(mr("1"), mr("N")) + msum(
        msub(mr("p"), mr("M")) + mparen(mr("v")) + mr("≥") + msub(mr("τ"), mr("f")),
        mr("|") + mr("\U0001d49e") + mparen(mr("v")) + mr("|"))))
    X.append(para("BodyText", rich(
        "where |\U0001d49e({i|v})| is the size of the context of {i|v} including {i|v}. We count nodes rather "
        "than milliseconds because our earlier per-transaction timings were dominated by background load on a "
        "shared machine."), '<w:ind w:firstLine="0pt"/>'))
    X.append(h2("Training Protocol"))
    X.append(body(
        "Every model has two layers with 64 hidden units and dropout 0.5, and is trained with Adam (learning "
        "rate 0.01, weight decay 5 × 10{sup|−4}), batch size 256 and 100 epochs. We keep the epoch with "
        "the best validation ROC-AUC as a deep copy of the weights. PyTorch's deterministic algorithms are "
        "switched on. Without them, three runs of the same seed gave PR-AUC 0.479, 0.440 and 0.484, a spread "
        "close to the spread between seeds; with them, repeated runs match exactly."))

    # --- IV. Experimental results and discussion
    X.append(h1("Experimental Results and Discussion"))
    X.append(h2("Experimental Setup"))
    X.append(body(
        "{ref|tab:folds} lists the five forward-chaining folds. Each fold trains on all earlier time steps, "
        "selects on the next five and tests on the five after that. A dark market closed at step 43 "
        "[@weber] and fold 5 falls after it. Every model does poorly there, but we keep the fold instead of "
        "picking favourable periods. We also report the split used in earlier Elliptic work (train 1–34, "
        "validation 35–40, test 41–49)."))
    X.append(table("Forward-chaining folds (time steps)", ["Fold", "Train", "Val.", "Test", "Test illicit"],
                   [["1", "1–19", "20–24", "25–29", "652"], ["2", "1–24", "25–29", "30–34", "591"],
                    ["3", "1–29", "30–34", "35–39", "447"], ["4", "1–34", "35–39", "40–44", "515"],
                    ["5", "1–39", "40–44", "45–49", "121"], ["Original split", "1–34", "35–40",
                                                                         "41–49", "524"]],
                   [63, 45, 45, 45, 45], ["start"] + ["center"] * 4))
    X.append(body(
        "The comparators are the MLP; GraphSAGE with Fixed-1 and Fixed-3 contexts; GraphSAGE with "
        "Random-matched depth, where each transaction's depth comes from a hash of its identifier with ACE's "
        "1/2/3-hop proportions; and GraphSAGE with the ACE context on its own. In each fold the best GNN is "
        "whichever of these four has the highest mean validation PR-AUC. Two cascade controls swap out the "
        "Stage 2 model: a second MLP trained from a different seed, which shows what ensembling alone gives, "
        "and the Random-matched GNN."))
    X.append(body("The main metric is PR-AUC, computed as average precision,"))
    X.append(equation(mr("AP", plain=True) + mr("=") + msum(mr("n"), mparen(msub(mr("R"), mr("n")) + mr("−")
                                                                            + msub(mr("R"), mr("n−1"))) + msub(mr("P"), mr("n")))))
    X.append(para("BodyText", rich(
        "where {i|P}{sub|n} and {i|R}{sub|n} are precision and recall at the {i|n}-th threshold. We also report "
        "ROC-AUC and the precision among the 100 highest scores (P@100). Paired comparisons use"),
        '<w:ind w:firstLine="0pt"/>'))
    X.append(equation(mr("t=") + mfrac(mbar(mr("d")), msub(mr("s"), mr("d")) + mr("/") + msqrt(mr("k")))))
    X.append(para("BodyText", rich(
        "where d̄ and {i|s}{sub|d} are the mean and standard deviation of {i|k} paired differences."),
        '<w:ind w:firstLine="0pt"/>'))
    X.append(body(
        "The method was designed in two passes. An exploratory cross-validation with seeds 42, 123 and 456 "
        "compared candidate second-opinion models. The cascade with the ACE-context GNN was then frozen in a "
        "written pre-registration and tested on seeds 789, 2024 and 3000, none of which had been used on folds "
        "1–5. The hypotheses were that the cascade beats the MLP (H1), the best GNN (H2) and the MLP-only "
        "cascade (H3). Each was tested one-sided over the 15 fold × seed pairs with Holm correction, and "
        "counted as confirmed only if it was significant and positive in at least four of the five folds."))

    X.append(h2("Confirmation Results"))
    X.append(table("Confirmation run, seeds 789, 2024, 3000 (mean of fold means; ± is the SD across folds)",
                   ["Model", "PR-AUC", "ROC", "P@100", "Nodes/tx", "GNN"], summary_rows(CA),
                   [72, 52, 25, 30, 36, 28]))
    X.append(table("Pre-registered tests on the confirmation seeds (PR-AUC, one-sided, Holm-adjusted)",
                   ["ACE cascade vs.", "Δ [95% CI]", "Folds", "Holm p"],
                   [ci_row("MLP (H1)", r1, r1.holm), ci_row("Best GNN (H2)", r2, r2.holm),
                    ci_row("MLP-only cascade (H3)", r3, r3.holm)], [80, 88, 35, 40]))
    X.append(body(
        f"{{ref|tab:confirm}} summarises the confirmation run and {{ref|tab:hyp}} gives the pre-registered tests. "
        f"H1 holds: the cascade beat the MLP on all {N['h1u'].split('/')[1]} fold × seed pairs, by "
        f"{N['h1d'].lstrip('+')} on average (Holm {{i|p}} = {N['h1p']}). H2 and H3 do not. Against the best GNN "
        f"the 95% interval runs from {N['h2lo']} to {N['h2hi']}, so the honest claim is equal accuracy at lower "
        f"cost rather than higher accuracy. The cascade processed {N['cnodes']} nodes per transaction, while the "
        f"selected GNNs processed {N['bnodes']} and Fixed-3 processed {N['f3nodes']}. Against the MLP-only "
        f"cascade it was ahead in {N['h3f']} folds out of five, yet the gain ({N['h3d']}) is not significant, so "
        "we cannot rule out that a second, differently initialised model would do as well as the graph model. "
        "{ref|fig:cost} puts accuracy and cost on one plot."))
    X.append(figure("fig:cost", FIG / "cost_vs_prauc.png",
                    "PR-AUC against nodes processed per transaction on the confirmation seeds (mean over five "
                    "folds). Grey: standalone models; blue: cascade controls; orange star: ACE cascade."))

    X.append(h2("Behaviour Across Time"))
    X.append(body(
        "{ref|fig:folds} breaks the result down by fold. Absolute PR-AUC moves a lot over time: the same models "
        "score between 0.6 and 0.75 in folds 1–4 and under 0.1 in fold 5. The cascade is above the MLP in "
        "every fold. It falls below the best GNN in fold 3 and is level with it in fold 5, which is why H2 "
        f"fails. Comparisons should be read within a fold; the large standard deviations in {{ref|tab:confirm}} "
        "come from the gap between fold 5 and the rest."))
    X.append(figure("fig:folds", FIG / "perfold_prauc.png",
                    "Per-fold PR-AUC on the confirmation seeds (mean of three seeds)."))

    X.append(h2("Does the Structural Score Matter?"))
    X.append(table("Secondary contrasts on the confirmation seeds (PR-AUC, two-sided)",
                   ["Contrast", "Δ [95% CI]", "Folds", "p"],
                   [ci_row("Cascade: ACE GNN vs. Random GNN", SEC.iloc[0]), ci_row("ACE GNN vs. Fixed-3", SEC.iloc[1]),
                    ci_row("ACE GNN vs. Random-matched", SEC.iloc[2])], [95, 83, 33, 32]))
    X.append(body(
        f"{{ref|tab:secondary}} reports the secondary contrasts. Inside the cascade, replacing the ACE-context GNN "
        f"with the Random-matched GNN changes PR-AUC by {N['cr']} ({{i|p}} = {N['crp']}). On its own, the "
        f"ACE-context GNN beat Fixed-3 in {N['e_af3w']} of 5 folds on the exploratory seeds, but on the "
        f"confirmation seeds it trailed Fixed-3 by {N['af3']} ({{i|p}} = {N['af3p']}). The gain comes from "
        "escalating suspicious transactions to a graph model, not from the degree-and-density score choosing a "
        "depth for each node. We say this plainly because an earlier draft of this work credited the score."))

    X.append(h2("Exploratory Seeds and the Original Split"))
    X.append(table("PR-AUC on the exploratory seeds and on the original split",
                   ["Model", "Exploratory CV (3 seeds)", "Original split (5 seeds)"],
                   [[POL[p], f"{EA.loc[p].pr:.3f}", f"{HA.loc[p].pr:.3f} ± {HA.loc[p].sd:.3f}"] for p in ORDER],
                   [93, 70, 80]))
    X.append(body(
        f"{{ref|tab:explore}} gives the exploratory runs and the original split for transparency. On the original "
        f"split the graph second opinion beat the MLP-only cascade by {N['h_cm']} on {N['h_cmw']} seeds. Under "
        f"cross-validation that margin fell to {N['e_cm'].lstrip('+')} on the exploratory seeds and "
        f"{N['h3d'].lstrip('+')} on the fresh ones, where it was no longer significant. A study that used only "
        "the original split would have overstated what the graph adds."))

    X.append(h2("Audit Findings"))
    X.append(body(
        "{i|Checkpoint defect.} The original scripts stored best = model.state_dict(). In PyTorch that "
        "dictionary holds references to the live parameter tensors, so the saved \"best\" weights kept changing "
        "until the last epoch. Calling .copy() on it does not help, because only the dictionary is copied. "
        "Training the MLP with the same five seeds with and without a deep copy, the defect alone cost between "
        f"0.079 and 0.171 PR-AUC per seed. {{ref|tab:ckpt}} compares the earlier five-seed results, which had the "
        "defect, with our corrected 20-seed means on the original split."))
    X.append(table("Original split: earlier results with the checkpoint defect vs. corrected runs (PR-AUC)",
                   ["Model", "With defect (5 seeds)", "Corrected (20 seeds)"],
                   [["MLP", "0.383", "0.474"], ["GNN, Fixed-1", "0.380", "0.440"], ["GNN, Fixed-2", "0.368", "0.455"],
                    ["GNN, Fixed-3", "0.407", "0.442"], ["GNN, ACE context", "0.398", "0.465"],
                    ["GNN, Random-matched", "0.438", "0.459"]], [93, 75, 75]))
    X.append(body(
        "{i|Why the MLP is strong.} Of the 165 features, 72 already summarise each node's neighbourhood. With "
        "all features the MLP reached 0.474 ± 0.027 PR-AUC over 20 seeds on the original split, and no "
        "causal GNN context beat it significantly. With only the 93 local features the MLP fell to 0.348, and "
        "a GNN over two hops of predecessors beat it by 0.054 ({i|p} = 0.004, 14 seeds). On Elliptic, graph "
        "context helps mostly where the hand-built neighbourhood features do not already carry it."))
    X.append(body(
        "{i|Reverse edges.} Adding reverse edges lets a transaction receive messages from the transactions that "
        "later spend its outputs. This raised PR-AUC by 0.072 over predecessor-only context (Holm {i|p} = "
        "0.0003, 20 seeds). Those successors do not exist when the transaction is scored, so the gain is not "
        "available in deployment, and studies that treat the Elliptic graph as undirected may be reporting it."))
    X.append(h2("Limitations"))
    X.append(body(
        "We tested one dataset. We looked for a second public fraud graph with a leakage-safe chronological "
        "split and at least 200 illicit test transactions and did not find one. Cost is counted in nodes, not "
        "milliseconds. The cascade settings are chosen on a five-step validation window, and the realised "
        "escalation rate moves with score drift. Fold 5 has only 121 illicit transactions. The method was "
        "chosen after an exploratory run; the fresh seeds guard against seed-level overfitting but reuse the "
        "same time folds."))

    # --- V. Conclusion
    X.append(h1("Conclusion"))
    X.append(body(
        "On Elliptic, extracting a fixed {i|k}-hop neighbourhood for every transaction costs a lot and, once "
        "evaluation errors are removed, buys little over a node-only MLP. Sending only the transactions the "
        "MLP already finds suspicious to a mixed-depth GNN beat the MLP in every fold on unseen seeds and "
        "matched the best standalone GNN while processing about a quarter of its nodes. Two results we hoped "
        "for did not hold: the cascade is not significantly more accurate than the best GNN, and its lead over "
        "an MLP-only cascade is not significant, so part of the gain may be ordinary ensembling. The "
        "degree-and-density routing score is not where the gain comes from. The next test we would run is the "
        "same cascade on a second fraud graph with a leakage-safe temporal split."))

    # --- References (numbered by first citation; template style auto-numbers [n])
    X.append(para("Heading5", run("References"), "<w:keepNext/>"))
    unused = [k for k in BIB if k not in CITE_ORDER]
    assert not unused, f"uncited references: {unused}"
    for k in CITE_ORDER:
        X.append(para("references", rich(BIB[k]), '<w:ind w:start="17.70pt" w:hanging="17.70pt"/>'))

    # --- Sample code
    X.append(para("Heading5", run("Appendix: Sample Code"), "<w:keepNext/>"))
    X.append(body(
        "The listing below is the core of the cascade, simplified from src/evaluation/run_v2_confirm_analysis.py "
        "in the project repository. The repository also holds the training code, per-seed predictions and the "
        "pre-registration documents."))
    X.append(code(SAMPLE_CODE.strip("\n").split("\n")))
    return "".join(X)


def i_p(x):
    return x  # plain-text p inside the abstract (the abstract style is bold; italics read badly there)


SAMPLE_CODE = r'''
import numpy as np
from sklearn.metrics import (
    average_precision_score as ap)

def ecdf(ref):
    s = np.sort(ref)
    return lambda x: np.searchsorted(
        s, x, side="right") / len(s)

def ace_hops(deg, dens, t1=0.86, t2=0.93):
    c = (0.70 * (1 - min(deg / 10, 1))
         + 0.30 * (1 - dens))
    return 1 if c < t1 else (2 if c < t2 else 3)

def cascade(pm, pg, ref_m, ref_g, thr, w):
    rm, rg = ecdf(ref_m)(pm), ecdf(ref_g)(pg)
    esc = pm >= thr              # suspicion gate
    s = rm.copy()
    s[esc] = (1 - w) * rm[esc] + w * rg[esc]
    return s, esc

def choose_f_w(val, y, tol=0.005,
               F=(.05, .1, .2, .3, .4, .6, .8, 1),
               W=(.25, .5, .75)):
    grid = []
    for f in F:
        for w in W:
            prs = []
            for pm, pg in val:   # one pair per seed
                thr = (np.quantile(pm, 1 - f)
                       if f < 1 else -np.inf)
                s, _ = cascade(pm, pg, pm, pg, thr, w)
                prs.append(ap(y, s))
            grid.append((f, w, np.mean(prs)))
    best = max(g[2] for g in grid)
    ok = [g for g in grid if g[2] >= best - tol]
    return min(ok, key=lambda g: (g[0], -g[2]))[:2]
'''

# ----------------------------------------------------------------------------- sections + package
SECT_TITLE = ('<w:sectPr><w:footerReference w:type="first" r:id="rId8"/><w:pgSz w:w="595.30pt" w:h="841.90pt" '
              'w:code="9"/><w:pgMar w:top="27pt" w:right="44.65pt" w:bottom="72pt" w:left="44.65pt" w:header="36pt" '
              'w:footer="36pt" w:gutter="0pt"/><w:cols w:space="36pt"/><w:titlePg/><w:docGrid w:linePitch="360"/></w:sectPr>')
SECT_BODY = ('<w:sectPr><w:type w:val="continuous"/><w:pgSz w:w="595.30pt" w:h="841.90pt" w:code="9"/>'
             '<w:pgMar w:top="54pt" w:right="45.35pt" w:bottom="72pt" w:left="45.35pt" w:header="36pt" '
             'w:footer="36pt" w:gutter="0pt"/><w:cols w:num="2" w:space="18pt"/><w:docGrid w:linePitch="360"/></w:sectPr>')


def main():
    zin = zipfile.ZipFile(TEMPLATE)
    doc = zin.read("word/document.xml").decode("utf-8")
    root_open = doc[: doc.index("<w:body>")]
    new_doc = root_open + "<w:body>" + build_body() + SECT_BODY + "</w:body></w:document>"
    rels = zin.read("word/_rels/document.xml.rels").decode("utf-8")
    extra = "".join(f'<Relationship Id="{rid}" Type="{IMG_REL}" Target="media/{fn}"/>' for rid, fn, _ in MEDIA)
    rels = rels.replace("</Relationships>", extra + "</Relationships>")
    ctypes = zin.read("[Content_Types].xml").decode("utf-8")
    if 'Extension="png"' not in ctypes:
        ctypes = ctypes.replace('<Default Extension="xml"', '<Default Extension="png" ContentType="image/png"/><Default Extension="xml"')
    tmp = OUT.with_suffix(".tmp.docx")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zout:
        for item in zin.infolist():
            if item.filename.startswith("word/media/"):
                continue
            data = zin.read(item.filename)
            if item.filename == "word/document.xml":
                data = new_doc.encode("utf-8")
            elif item.filename == "word/_rels/document.xml.rels":
                data = rels.encode("utf-8")
            elif item.filename == "[Content_Types].xml":
                data = ctypes.encode("utf-8")
            zout.writestr(item, data)
        for _, fn, blob in MEDIA:
            zout.writestr(f"word/media/{fn}", blob)
    shutil.move(tmp, OUT)
    print(f"wrote {OUT}  ({len(CITE_ORDER)} references, {len(MEDIA)} figures, {EQN[0]} equations)")


if __name__ == "__main__":
    main()
