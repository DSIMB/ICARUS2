"""Shared style for the figures of the ICARUS 2 paper.

Arial, 5-7 pt text, 8 pt bold lowercase panel letters, no gridlines, 180 mm maximum width.
Colour: ICARUS in blue, its strongest competitor in orange, every other program in a grey; identity is
always carried by a label too, never by colour alone.
"""
import os

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

MM = 1 / 25.4
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.environ.get("ICARUS_BENCHMARK_ROOT", os.path.join(HERE, "..", "..")))
OUT = os.path.abspath(os.environ.get("ICARUS_FIG_OUT", os.path.join(HERE, "out")))
os.makedirs(OUT, exist_ok=True)

INK, INK2, MUTED, HAIR = "#1a1a1a", "#46453f", "#86847e", "#d6d4cf"
ICARUS = "#2a78d6"
ICARUS_L = "#9ec5f4"
RIVAL = "#eb6834"          # LoL-align in search, FoldMason in multiple alignment
RIVAL_L = "#f6b79c"
GREYS = ["#4f4e49", "#77756f", "#9c9a93", "#bdbab3"]
OTHER = "#8f8d86"

plt.rcParams.update({
    "font.family": "Arial", "font.size": 6.0,
    "axes.titlesize": 6.5, "axes.labelsize": 6.0, "xtick.labelsize": 5.5, "ytick.labelsize": 5.5,
    "legend.fontsize": 5.5, "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5,
    "xtick.major.size": 2.0, "ytick.major.size": 2.0, "xtick.major.pad": 1.5, "ytick.major.pad": 1.5,
    "axes.labelpad": 2.0, "axes.edgecolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.labelcolor": INK, "text.color": INK, "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": False, "lines.linewidth": 0.9, "pdf.fonttype": 42, "ps.fonttype": 42,
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "legend.frameon": False, "figure.dpi": 200, "savefig.dpi": 600,
})


def color_of(program):
    p = program.lower()
    if p.startswith("icarus"):
        return ICARUS
    if p.startswith("lol-align") or p.startswith("foldmason"):
        return RIVAL
    return OTHER


def figure(width_mm, height_mm):
    return plt.figure(figsize=(width_mm * MM, height_mm * MM))


def axes_mm(fig, x, y, w, h, W, H):
    """An axes placed in millimetres from the top-left corner of a W x H mm figure."""
    return fig.add_axes([x / W, 1 - (y + h) / H, w / W, h / H])


def letter(fig, x, y, s, W, H):
    fig.text(x / W, 1 - y / H, s, fontsize=8, fontweight="bold", va="top", ha="left")


def note(fig, x, y, s, W, H, **kw):
    kw.setdefault("fontsize", 6.0)
    fig.text(x / W, 1 - y / H, s, va="top", ha="left", **kw)


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=600)
    fig.savefig(os.path.join(OUT, name + "_preview.png"), dpi=200)


def dotplot(ax, rows, xlim, xlabel=None, value_fmt="{:.1f}", label_values=True, show_names=True, size=3.4,
            value_x=None):
    """rows: list of (name, mean, low, high, colour or None, bold?) drawn top to bottom."""
    n = len(rows)
    for i, (name, m, lo, hi, col, bold) in enumerate(rows):
        y = n - 1 - i
        c = col or color_of(name)
        if lo is not None and hi is not None:
            ax.plot([lo, hi], [y, y], color=c, lw=0.8, solid_capstyle="butt", zorder=2)
        ax.plot([m], [y], "o", ms=size, color=c, mec="white", mew=0.4, zorder=3)
        if label_values:
            ax.text(value_x if value_x is not None else xlim[1], y, value_fmt.format(m), ha="right" if value_x is None
                    else "left", va="center", fontsize=5.3, color=INK if bold else INK2,
                    fontweight="bold" if bold else "normal")
    ax.set_yticks(range(n))
    ax.set_yticklabels([r[0] for r in rows][::-1] if show_names else [])
    for t, r in zip(ax.get_yticklabels(), rows[::-1]):
        if r[5]:
            t.set_fontweight("bold")
    ax.set_ylim(-0.7, n - 0.3)
    ax.set_xlim(*xlim)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    if xlabel:
        ax.set_xlabel(xlabel)
    return ax


# ---------------------------------------------------------------- helpers of Figures 3 and 4 (prefix f34_)
def f34_xy(x, y, W, H):
    """Figure fraction of a point given in millimetres from the top-left corner."""
    return x / W, 1 - y / H


def f34_glyph(fig, x, y, W, H, marker="o", color=ICARUS, filled=True, ms=3.0, mew=0.7):
    """A single marker drawn in figure millimetres (for keys)."""
    from matplotlib.lines import Line2D
    fx, fy = f34_xy(x, y, W, H)
    fig.add_artist(Line2D([fx], [fy], marker=marker, ms=ms, color=color, mfc=color if filled else "white",
                          mec=color, mew=mew, ls="none", transform=fig.transFigure))


def f34_line(fig, x0, x1, y, W, H, color=INK2, lw=0.8, **kw):
    """A horizontal segment drawn in figure millimetres (for keys)."""
    from matplotlib.lines import Line2D
    a, fy = f34_xy(x0, y, W, H)
    b, _ = f34_xy(x1, y, W, H)
    fig.add_artist(Line2D([a, b], [fy, fy], color=color, lw=lw, transform=fig.transFigure,
                          solid_capstyle="butt", **kw))


def f34_band(fig, x0, y0, x1, y1, W, H, color="#f3f2ee"):
    """A filled rectangle in figure millimetres, drawn behind every axes."""
    from matplotlib.patches import Rectangle
    fx0, fy1 = f34_xy(x0, y1, W, H)
    fig.add_artist(Rectangle((fx0, fy1), (x1 - x0) / W, (y1 - y0) / H, facecolor=color, edgecolor="none",
                             transform=fig.transFigure, zorder=-10))
