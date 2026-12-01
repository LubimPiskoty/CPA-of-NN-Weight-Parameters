"""Plot helper shared by the notebooks and ablation.py.

plot() draws a matplotlib preview and writes the same data twice:
  <fig_dir>/<name>.tex    pgfplots figure with inline coordinates (\\input in the thesis)
  <table_dir>/<name>.txt  tab-separated table: header row, first column `x`, then one column per series named
                          after its label (or after the plot when it has a single unlabelled series); error bars
                          get an extra `<column>_err` column; series with different `x` share the rows and have
                          `nan` where they have no point. Read by the standalone graphs in paper/fig/.

A series is a dict with `x`, `y` and optionally `yerr` (error bars), `color` (a name known to both matplotlib and
xcolor), `label` (legend entry), `marker` ('o' or 'x'), `line` (False for points only), `lw` and `alpha`.
"""
import os

import numpy as np
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG_DIR = os.path.join(ROOT, "results", "figures")
TABLE_DIR = os.path.join(ROOT, "paper", "fig")
TIKZ_MAX_POINTS = 300          # longer series are thinned out in the .tex file to keep LaTeX fast


def _fmt(v):
    return f"{float(v):.6g}"


def plot(name, series, xlabel, ylabel, title=None, xlog=False, xlim=None, ylim=None,
         legend_pos="south east", figsize=(6.5, 3.8), fig_dir=None, table_dir=None, show=True):
    """Preview the plot and write <fig_dir>/<name>.tex and <table_dir>/<name>.txt.
    With show=False the preview is saved as <fig_dir>/<name>.png instead of being displayed."""
    fig_dir, table_dir = fig_dir or FIG_DIR, table_dir or TABLE_DIR
    os.makedirs(fig_dir, exist_ok=True)

    # matplotlib preview
    plt.figure(figsize=figsize)
    for s in series:
        ls = '-' if s.get('line', True) else 'none'
        kw = dict(color=s.get('color', 'blue'), label=s.get('label'), ls=ls, marker=s.get('marker'), ms=4,
                  alpha=s.get('alpha', 1))
        if s.get('yerr') is not None:
            plt.errorbar(s['x'], s['y'], yerr=s['yerr'], capsize=3, **kw)
        else:
            plt.plot(s['x'], s['y'], lw=s.get('lw', 1), **kw)
    if xlog:
        plt.xscale('log')
    if xlim:
        plt.xlim(*xlim)
    if ylim:
        plt.ylim(*ylim)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    if title:
        plt.title(title)
    if any(s.get('label') for s in series):
        plt.legend()
    if show:
        plt.show()
    else:
        plt.savefig(os.path.join(fig_dir, f"{name}.png"), dpi=130, bbox_inches="tight")
        plt.close()

    # pgfplots
    opts = [f"xlabel={{{xlabel}}}", f"ylabel={{{ylabel}}}", "width=0.9\\linewidth", "height=6cm",
            "grid=major", "grid style={gray!25}", f"legend pos={legend_pos}", "legend cell align=left"]
    if xlog:
        opts.append("xmode=log")
    if xlim:
        opts += [f"xmin={_fmt(xlim[0])}", f"xmax={_fmt(xlim[1])}"]
    if ylim:
        opts += [f"ymin={_fmt(ylim[0])}", f"ymax={_fmt(ylim[1])}"]
    out = ["\\begin{tikzpicture}", "\\begin{axis}[", *[f"  {o}," for o in opts], "]"]
    for s in series:
        x, y = np.asarray(s['x']), np.asarray(s['y'])
        idx = np.unique(np.linspace(0, len(x) - 1, min(len(x), TIKZ_MAX_POINTS)).round().astype(int))
        style = [s.get('color', 'blue'), "thick" if s.get('lw', 1) > 1 else "semithick"]
        style.append({'o': "mark=*, mark size=1.5pt", 'x': "mark=x, mark size=2.5pt"}.get(s.get('marker'), "no marks"))
        if not s.get('line', True):
            style.append("only marks")
        if s.get('alpha', 1) < 1:
            style.append(f"opacity={_fmt(s['alpha'])}")
        if not s.get('label'):
            style.append("forget plot")
        if s.get('yerr') is not None:
            e = np.asarray(s['yerr'])
            style.append(f"error bars/.cd, y dir=both, y explicit, error bar style={{{style[0]}}}")
            coords = " ".join(f"({_fmt(x[i])},{_fmt(y[i])}) +- (0,{_fmt(e[i] if e.ndim else e)})" for i in idx)
        else:
            coords = " ".join(f"({_fmt(x[i])},{_fmt(y[i])})" for i in idx)
        out.append(f"\\addplot[{', '.join(style)}] coordinates {{{coords}}};")
        if s.get('label'):
            out.append(f"\\addlegendentry{{{s['label']}}}")
    out += ["\\end{axis}", "\\end{tikzpicture}"]

    path = os.path.join(fig_dir, f"{name}.tex")
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")
    print(f"saved {os.path.relpath(path)}")
    save_table(name, series, table_dir)


def save_table(name, series, table_dir=None):
    """Write the data of all series to <table_dir>/<name>.txt: column x, then one column per series."""
    table_dir = table_dir or TABLE_DIR
    xs = np.unique(np.concatenate([np.asarray(s['x'], dtype=float) for s in series]))
    header, cols = ["x"], [xs]
    for i, s in enumerate(series):
        col = s['label'].replace(' ', '_') if s.get('label') else (name if len(series) == 1 else f"series{i}")
        pos = np.searchsorted(xs, np.asarray(s['x'], dtype=float))
        y = np.full(len(xs), np.nan)
        y[pos] = s['y']
        header.append(col)
        cols.append(y)
        if s.get('yerr') is not None:
            e = np.full(len(xs), np.nan)
            e[pos] = s['yerr']
            header.append(f"{col}_err")
            cols.append(e)
    os.makedirs(table_dir, exist_ok=True)
    path = os.path.join(table_dir, f"{name}.txt")
    with open(path, "w") as f:
        f.write("\t".join(header) + "\n")
        for row in zip(*cols):
            f.write("\t".join("nan" if np.isnan(v) else _fmt(v) for v in row) + "\n")
    print(f"saved {os.path.relpath(path)}")
