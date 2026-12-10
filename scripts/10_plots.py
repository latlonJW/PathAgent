"""Plot figures from outputs/runs/<exp>/report_<split>.md.

Usage: python scripts/10_plots.py [--exp qwen7b] [--split test]
Writes PNG + PDF to outputs/runs/<exp>/figures/.
"""
import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

# Categorical palette, fixed order (entity -> color never changes between figures)
C = {
    "rotate": "#257de0",
    "path": "#f47230",
    "llm_notools": "#00b894",
    "llm_static": "#f2a600",
    "pathagent": "#6a4ce2",
}
GRAY = "#9c9c9c"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
LABEL = {
    "rotate": "RotatE",
    "path": "Rules/Path",
    "llm_notools": "LLM (no tools)",
    "llm_static": "LLM (static evidence)",
    "pathagent": "PathAgent",
    "llm_notools_anon": "LLM (no tools), anon",
    "pathagent_anon": "PathAgent, anon",
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": INK2,
    "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "axes.titlesize": 11, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.titlelocation": "left",
})


def parse_tables(md: str):
    """Return {section_heading: [table_dict, ...]} where table_dict is {row_key: {col: str}}."""
    out, heading, lines = {}, None, md.splitlines()
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("#"):
            heading = ln.lstrip("# ").strip()
        elif ln.startswith("**"):
            heading = ln.split("**")[1]
        if ln.startswith("|") and i + 1 < len(lines) and set(lines[i + 1].replace("|", "").strip()) <= set("-: "):
            cols = [c.strip() for c in ln.strip("|").split("|")]
            rows = {}
            i += 2
            while i < len(lines) and lines[i].startswith("|"):
                cells = [c.strip() for c in lines[i].strip("|").split("|")]
                rows[cells[0]] = dict(zip(cols, cells))
                i += 1
            out.setdefault(heading, []).append(rows)
            continue
        i += 1
    return out


def f(x):
    return float(x)


def ci(s):
    lo, hi = re.findall(r"[-\d.]+", s)
    return float(lo), float(hi)


def save(fig, outdir, name):
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(outdir / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", outdir / f"{name}.png")


def fig_main(T, oracle, outdir):
    rows = T["1. Main results (filtered)"][0]
    order = ["rotate", "path", "pathagent", "llm_notools", "llm_static"]
    order = sorted([r for r in order if r in rows], key=lambda r: f(rows[r]["MRR"]))
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4), gridspec_kw={"width_ratios": [1.2, 1]})
    ax = axes[0]
    for y, r in enumerate(order):
        m = f(rows[r]["MRR"]); lo, hi = ci(rows[r]["95% CI"])
        ax.barh(y, m, height=0.55, color=C[r])
        ax.errorbar(m, y, xerr=[[m - lo], [hi - m]], fmt="none", ecolor=INK, elinewidth=1, capsize=3)
        ax.text(hi + 0.005, y, f"{m:.3f}", va="center", color=INK, fontsize=9)
    ax.set_yticks(range(len(order)), [LABEL[r] for r in order])
    ax.set_xlim(0, 0.45); ax.grid(axis="y", visible=False)
    ax.set_xlabel("MRR (filtered), 95% CI")
    ax.set_title("Test MRR, top-20 reranking")

    ax = axes[1]
    metrics = ["H@1", "H@3", "H@10"]
    w = 0.8 / len(order)
    for k, r in enumerate(order[::-1]):
        xs = [i + (k - (len(order) - 1) / 2) * w for i in range(len(metrics))]
        ax.bar(xs, [f(rows[r][m]) for m in metrics], width=w * 0.9, color=C[r], label=LABEL[r])
    ax.axhline(oracle, color=INK2, ls="--", lw=1)
    ax.text(-0.45, oracle + 0.012, f"oracle (gold in top-20) = {oracle:.3f}",
            ha="left", color=INK2, fontsize=8.5)
    ax.set_xticks(range(len(metrics)), metrics); ax.set_ylim(0, 0.75)
    ax.grid(axis="x", visible=False); ax.set_title("Hits@k")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=3)
    save(fig, outdir, "fig1_main_results")


def fig_graph_dependence(T, outdir):
    anon = T["Entity anonymization"][0]
    cf = T["Evidence removal"][0]
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))

    ax = axes[0]
    for x, r in enumerate(["llm_notools", "pathagent"]):
        if r not in anon:
            continue
        o, a = f(anon[r]["MRR orig"]), f(anon[r]["MRR anon"])
        ax.bar(x - 0.18, o, 0.34, color=C[r])
        ax.bar(x + 0.18, a, 0.34, color=C[r], alpha=0.45, hatch="////", edgecolor="white", lw=0)
        ax.text(x - 0.18, o + 0.005, f"{o:.3f}", ha="center", fontsize=8.5, color=INK)
        ax.text(x + 0.18, a + 0.005, f"{a:.3f}", ha="center", fontsize=8.5, color=INK)
        ax.annotate(f"Δ = {anon[r]['Δ_anon']}\nCI {anon[r]['95% CI']}", (x, max(o, a) + 0.035),
                    ha="center", fontsize=8.5, color=INK2)
    ax.set_xticks([0, 1], [LABEL["llm_notools"], LABEL["pathagent"]])
    ax.set_ylim(0, 0.5); ax.set_ylabel("MRR"); ax.grid(axis="x", visible=False)
    from matplotlib.patches import Patch
    ax.legend(handles=[Patch(color=GRAY, label="original names"),
                       Patch(facecolor=GRAY, alpha=0.45, hatch="////", edgecolor="white", label="anonymized")],
              fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.12), ncol=2)
    ax.set_title("Entity anonymization")

    ax = axes[1]
    keys = [k for k in ["cf_cited", "cf_random"] if k in cf]
    lab = {"cf_cited": "remove cited edges", "cf_random": "remove random edges\n(same count)"}
    col = {"cf_cited": C["pathagent"], "cf_random": GRAY}
    for x, k in enumerate(keys):
        v = f(cf[k]["flip rate"]); lo, hi = ci(cf[k]["95% CI"])
        ax.bar(x, v, 0.5, color=col[k])
        ax.errorbar(x, v, yerr=[[v - lo], [hi - v]], fmt="none", ecolor=INK, elinewidth=1, capsize=4)
        ax.text(x, hi + 0.015, f"{v:.1%}", ha="center", color=INK, fontsize=9)
    n = cf[keys[0]]["n"]; e = f(cf[keys[0]]["#edges removed"])
    ax.set_xticks(range(len(keys)), [lab[k] for k in keys])
    ax.set_ylim(0, 0.7); ax.set_ylabel("top-1 flip rate"); ax.grid(axis="x", visible=False)
    ax.set_title(f"Evidence removal (n={n}, avg {e:.1f} edges removed)")
    save(fig, outdir, "fig2_graph_dependence")


def fig_groups(T, outdir):
    runs = ["rotate", "path", "pathagent", "llm_static", "llm_notools"]
    specs = [("MRR by gold_evidence", ["none", "weak", "strong"], "gold-path evidence in graph"),
             ("MRR by rel_cat", ["1-1", "1-N", "N-1", "N-N"], "relation category"),
             ("MRR by deg_bucket", ["low", "mid", "high"], "query-entity degree")]
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6), sharey=True)
    for ax, (sec, groups, xl) in zip(axes, specs):
        tab = T["2. " + sec][0]
        cols = {g: next(c for c in next(iter(tab.values())) if c.startswith(g + " ")) for g in groups}
        w = 0.8 / len(runs)
        for k, r in enumerate(runs):
            xs = [i + (k - (len(runs) - 1) / 2) * w for i in range(len(groups))]
            ax.bar(xs, [f(tab[r][cols[g]]) for g in groups], width=w * 0.9, color=C[r], label=LABEL[r])
        ax.set_xticks(range(len(groups)), [cols[g] for g in groups], fontsize=8.5)
        ax.set_xlabel(xl); ax.grid(axis="x", visible=False); ax.set_title(sec.replace("MRR by ", "MRR by "))
    axes[0].set_ylabel("MRR"); axes[0].legend(fontsize=8, loc="upper left")
    save(fig, outdir, "fig3_group_analysis")


def fig_faithfulness(T, outdir):
    tab = T["3. Path faithfulness"][0]
    mets = ["parse_rate", "exists_rate", "valid_rate", "grounded_rate", "top1_cited_rate", "top1_valid_rate"]
    runs = [r for r in ["pathagent", "pathagent_anon"] if r in tab]
    fig, ax = plt.subplots(figsize=(8, 3.2))
    for k, r in enumerate(runs):
        xs = [i + (k - 0.5) * 0.36 for i in range(len(mets))]
        kw = dict(color=C["pathagent"])
        if r.endswith("_anon"):
            kw.update(alpha=0.45, hatch="////", edgecolor="white", lw=0)
        ax.bar(xs, [f(tab[r][m]) for m in mets], 0.34, label=LABEL[r], **kw)
    ax.set_xticks(range(len(mets)), [m.replace("_rate", "").replace("_", " ") for m in mets])
    ax.set_ylim(0.8, 1.0); ax.set_ylabel("rate"); ax.grid(axis="x", visible=False)
    ax.legend(fontsize=8, loc="lower left"); ax.set_title("Path faithfulness of cited evidence (y-axis starts at 0.8)")
    save(fig, outdir, "fig4_faithfulness")


def fig_ablation(V, outdir):
    rows = V.get("1. Main results (filtered)", [{}])[0]
    runs = [r for r in ["rotate", "path", "llm_notools", "pathagent_T3", "pathagent_T6"] if r in rows]
    if not runs:
        return
    col = dict(C, pathagent_T3="#9887ef", pathagent_T6=C["pathagent"])
    lab = dict(LABEL, pathagent_T3="PathAgent T=3", pathagent_T6="PathAgent T=6")
    fig, ax = plt.subplots(figsize=(6, 2.8))
    for y, r in enumerate(runs):
        m = f(rows[r]["MRR"]); ax.barh(y, m, 0.55, color=col[r])
        ax.text(m + 0.004, y, f"{m:.3f}", va="center", fontsize=9, color=INK)
    ax.set_yticks(range(len(runs)), [lab[r] for r in runs]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("MRR"); ax.set_title("Valid: tool-budget ablation")
    save(fig, outdir, "fig5_valid_tool_budget")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", default="qwen7b")
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    root = Path("outputs/runs") / a.exp
    outdir = root / "figures"; outdir.mkdir(exist_ok=True)
    md = (root / f"report_{a.split}.md").read_text()
    T = parse_tables(md)
    oracle = float(re.search(r"ceiling\): \*\*([\d.]+)", md).group(1))
    fig_main(T, oracle, outdir)
    fig_graph_dependence(T, outdir)
    fig_groups(T, outdir)
    fig_faithfulness(T, outdir)
    vp = root / "report_valid.md"
    if vp.exists():
        fig_ablation(parse_tables(vp.read_text()), outdir)


if __name__ == "__main__":
    main()
