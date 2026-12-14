"""fig_summary.pdf (Figure S15) and fig_params.pdf (Figure S25) from the shipped plot data.

The plotting code is that of make_fig_summary.py and make_fig_params.py in
supplementary_min/scripts/article_numbers/ of the supplement (Pass 12,
2026-11-10, greyscale), with the file locations changed (the inputs are read from data/ and the PDFs are
written to figures/) and one change taken from the committed fig_summary.pdf:
its panel (b) legend is at the upper right (see the comment there).

fig_summary reads data/trend_ci.dat, data/percycle50.dat and
data/h_V4_<generator>_<arm>.dat.
fig_params reads data/params_full.dat and data/params_onepoch.dat. The
supplement's make_fig_params.py first writes these two files from the full
training summaries, the LLMatic descriptor sidecars and the read-only LEMUR
database; that part needs the raw run tree and is not repeated here, so this
script starts from the two files it wrote, which ship with the article.

usage: python fig_summary_params.py [DATA_DIR] [FIG_DIR]
"""
import os
import statistics as st
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

RC = {"font.family": "serif", "font.serif": ["STIXGeneral"], "mathtext.fontset": "stix"}


def _fig_summary(data, figdir):
    SIG = {("Qwen", "Vanilla", "25", "yield"), ("DeepSeek", "Vanilla", "50", "yield"),
           ("DeepSeek", "Vanilla", "50", "dupl"), ("Qwen", "LLMatic_R1", "50", "best")}
    rows = [l.split() for l in open(os.path.join(data, "trend_ci.dat")).read().splitlines()[1:]]
    groups = [("25", "yield", "Yield, 25 cycles"), ("25", "best", "Best acc., 25 cycles"),
              ("50", "yield", "Yield, 50 cycles"), ("50", "best", "Best acc., 50 cycles"),
              ("50", "dupl", "Duplicates, 50 cycles")]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.0, 3.0), gridspec_kw={"width_ratios": [1.15, 1]})
    y = 0; yt = []; yl = []
    for hz, met, lab in groups:
        sel = [r for r in rows if r[2] == hz and r[3] == met]
        start = y
        for g, run, _, _, rho, lo, hi in sel:
            rho, lo, hi = float(rho), float(lo), float(hi)
            sig = (g, run, hz, met) in SIG
            ax1.plot([lo, hi], [y, y], color="0.35", lw=0.8)
            ax1.plot([rho], [y], marker="o", ms=3.2, color="k", mfc="k" if sig else "white", mew=0.8)
            y += 1
        yt.append((start + y - 1) / 2); yl.append(lab); y += 1.2
    ax1.axvline(0, color="0.5", lw=0.6, ls=":")
    ax1.set_yticks(yt); ax1.set_yticklabels(yl, fontsize=7); ax1.invert_yaxis()
    ax1.set_xlim(-1, 1); ax1.set_xlabel(r"Spearman $\rho$ with the cycle (95% interval)", fontsize=8)
    ax1.tick_params(axis="x", labelsize=7)
    ax1.set_title("(a) Trends per run; filled: significant after Bonferroni", fontsize=8)
    pc = open(os.path.join(data, "percycle50.dat")).read()
    cols = pc.split("\n")[0].split()
    rows50 = [list(map(float, l.split())) for l in pc.splitlines()[1:] if l.strip()]
    style = {"qwen": "-", "deepseek": "--", "mistral": ":"}
    mk = {"vanilla": "s", "llmatic": "D"}
    for gen in ("qwen", "deepseek", "mistral"):
        for arm in ("vanilla", "llmatic"):
            ci = cols.index(f"{gen}{arm}P")
            ax2.plot([r[0] for r in rows50], [r[ci] for r in rows50], color="0.6", lw=0.8, ls=style[gen])
            hv = [l.split() for l in open(os.path.join(data, f"h_V4_{gen}_{arm}.dat")).read().splitlines()[1:]]
            xs = [int(c) + 1 for c, _ in hv]; ys = [float(v) for _, v in hv]
            ax2.plot(xs, ys, color="k", lw=0.9, ls=style[gen], marker=mk[arm], ms=3,
                     mfc="white" if arm == "llmatic" else "k")
            print(gen, arm, "H_test", list(zip(xs, ys)), "P start c1/c26/c50",
                  rows50[0][ci], rows50[25][ci], rows50[49][ci])
    ax2.set_yscale("log"); ax2.set_xlim(0, 52); ax2.set_xlabel("Start of cycle", fontsize=8)
    ax2.set_ylabel("Loss (log scale)", fontsize=8); ax2.tick_params(labelsize=7)
    ax2.set_title("(b) Training loss P (grey) and held-out H on test (black)", fontsize=8)
    h = [Line2D([], [], color="k", ls=style[g], lw=0.9,
                label={"qwen": "Qwen", "deepseek": "DeepSeek", "mistral": "Mistral"}[g]) for g in style] + \
        [Line2D([], [], color="k", ls="", marker=mk[a], mfc="white" if a == "llmatic" else "k", ms=3,
                label=a.replace("llmatic", "LLMatic").replace("vanilla", "Vanilla")) for a in mk]
    # The supplement's script places this legend at "lower left" (the version of
    # 2026-11-10). The figure in the article (2026-11-13) has it at the upper
    # right, clear of the grey Mistral curve; no script of that version shipped,
    # so the position is taken from the committed PDF.
    ax2.legend(handles=h, fontsize=6, loc="upper right", ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_summary.pdf"))
    plt.close(fig)
    print("rows plotted:", len(rows), "significant marked:", sorted(SIG))


def _fig_params(data, figdir):
    rows = []
    for l in open(os.path.join(data, "params_full.dat")).read().splitlines()[1:]:
        if l.strip():
            lab, p, m, sd, g = l.split()
            rows.append((lab, int(p), float(m), float(sd), g == "1"))
    gen = []; corp = []
    for l in open(os.path.join(data, "params_onepoch.dat")).read().splitlines()[1:]:
        if l.strip():
            src, p, a = l.split()
            (gen if src == "generated" else corp).append((int(p), float(a)))
    POS = {"bffdec63": (2.1, 0.9005), "1bd10d58": (5.8, 0.8960), "e494fa09": (5.8, 0.8890),
           "05b31463": (5.8, 0.8820), "c862d38a": (5.5, 0.9035)}
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(7.16, 2.5))
    for lab, p, m, sd, g in rows:
        ax1.errorbar(p / 1e6, m, yerr=sd, fmt="o" if g else "s", color="0.45" if g else "k", ms=4, capsize=2)
        tx, ty = POS.get(lab, (p / 1e6 * 1.08, m - 0.002))
        ax1.text(tx, ty, lab, fontsize=6, va="center")
    ax1.set_xscale("log"); ax1.set_xlim(2, 80); ax1.set_ylim(0.78, 0.92)
    ax1.set_xticks([2, 5, 10, 20, 50]); ax1.set_xticklabels(["2", "5", "10", "20", "50"]); ax1.minorticks_off()
    ax1.set_xlabel("Parameters (M)", fontsize=8); ax1.set_ylabel("Final test acc. (50 ep., aug.)", fontsize=8)
    ax1.tick_params(labelsize=7); ax1.set_title("(a) Full training, 3 seeds", fontsize=8)
    ax2.scatter([p / 1e6 for p, _ in corp], [a for _, a in corp], s=2, c="0.75",
                label="ga- corpus (stored settings)", rasterized=True)
    ax2.scatter([p / 1e6 for p, _ in gen], [a for _, a in gen], s=5, c="k", marker="x", linewidths=0.4,
                alpha=0.6, label="generated (LLMatic runs)", rasterized=True)
    ax2.set_xscale("log"); ax2.set_xlabel("Parameters (M)", fontsize=8); ax2.set_ylabel("One-epoch test acc.", fontsize=8)
    ax2.tick_params(labelsize=7); ax2.set_title("(b) One epoch", fontsize=8)
    ax2.legend(fontsize=6, loc="lower right", markerscale=3)
    fig.tight_layout()
    fig.savefig(os.path.join(figdir, "fig_params.pdf"), dpi=300)
    plt.close(fig)
    print("full-trained:", [(l, round(p / 1e6, 2), round(m, 4), round(sd, 4)) for l, p, m, sd, _ in rows])
    gp = sorted(p for p, _ in gen); cp = sorted(p for p, _ in corp)
    print("generated (LLMatic runs): n=%d; params median %.2f M, range %.2f-%.2f M; acc median %.4f"
          % (len(gen), gp[len(gp) // 2] / 1e6, gp[0] / 1e6, gp[-1] / 1e6, st.median(a for _, a in gen)))
    print("ga- corpus with params and epoch-1 acc: n=%d; params median %.2f M, range %.2f-%.2f M; acc median %.4f"
          % (len(corp), cp[len(cp) // 2] / 1e6, cp[0] / 1e6, cp[-1] / 1e6, st.median(a for _, a in corp)))


def _isolated(fn, data, figdir):
    # matplotlib defaults plus the fonts of the supplement's scripts, whatever
    # an earlier figure script in the same process (run_all.py) has set
    with matplotlib.rc_context():
        plt.rcdefaults()
        plt.rcParams.update(RC)
        fn(data, figdir)


def fig_summary(data, figdir):
    _isolated(_fig_summary, data, figdir)


def fig_params(data, figdir):
    _isolated(_fig_params, data, figdir)


if __name__ == "__main__":
    root = os.path.normpath(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."))
    data = sys.argv[1] if len(sys.argv) > 1 else os.path.join(root, "data")
    figdir = sys.argv[2] if len(sys.argv) > 2 else os.path.join(root, "figures")
    fig_summary(data, figdir)
    fig_params(data, figdir)
