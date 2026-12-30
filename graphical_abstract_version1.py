"""Enriched graphical abstract, Version 1 (INPUT/METHOD/DISCOVERY layout), built from already-rendered main-text figures used as insets, uncropped to avoid cutting any label."""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Circle
from matplotlib.lines import Line2D
import matplotlib.image as mpimg
import numpy as np

PROJ = Path(__file__).resolve().parent
FIG = PROJ / "figures"

BLUE_HDR = "#2166ac"
GOLD_HDR = "#b8860b"
RED_HDR = "#b2182b"
NAVY = "#1b2a4a"
TEXT = "#1a202c"
GRAY_LIGHT = "#cbd5e0"


def text_width_data(fig, ax, s, fontsize, **kwargs):
    t = ax.text(0, 0, s, fontsize=fontsize, alpha=0, **kwargs)
    fig.canvas.draw()
    bbox = t.get_window_extent()
    inv = ax.transData.inverted()
    (x0, _), (x1, _) = inv.transform([[bbox.x0, bbox.y0], [bbox.x1, bbox.y1]])
    t.remove()
    return x1 - x0


def shadow_card(ax, cx, cy, w, h, color):
    shadow = FancyBboxPatch((cx - w / 2 + 0.06, cy - h / 2 - 0.06), w, h,
                             boxstyle="round,pad=0,rounding_size=0.12",
                             linewidth=0, facecolor="#00000022", zorder=1)
    ax.add_patch(shadow)
    card = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0,rounding_size=0.12",
                           linewidth=0.8, edgecolor="#d0d0d0", facecolor="white", zorder=2)
    ax.add_patch(card)


def header(ax, cx, top_y, w, text, color):
    h = 0.55
    hdr = FancyBboxPatch((cx - w / 2, top_y - h), w, h,
                          boxstyle="round,pad=0,rounding_size=0.12",
                          linewidth=0, facecolor=color, zorder=3)
    ax.add_patch(hdr)
    ax.text(cx, top_y - h / 2, text, ha="center", va="center", fontsize=11,
            color="white", fontweight="bold", zorder=4)


def body_text(ax, cx, cy, s, fontsize=8.6, color=TEXT, fontweight="normal", style="normal"):
    ax.text(cx, cy, s, ha="center", va="center", fontsize=fontsize, color=color,
            fontweight=fontweight, style=style, zorder=4, wrap=True)


def divider(ax, cx, y, w):
    ax.plot([cx - w / 2 + 0.15, cx + w / 2 - 0.15], [y, y], color="#e2e8f0", lw=0.9, zorder=3)


def named_box(ax, cx, cy, w, h, name, color):
    box = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                          boxstyle="round,pad=0,rounding_size=0.06",
                          linewidth=1.1, edgecolor=color, facecolor=color + "22", zorder=4)
    ax.add_patch(box)
    ax.text(cx, cy, name, ha="center", va="center", fontsize=7.6, color=TEXT,
            fontweight="bold", zorder=5)


def inset_image(ax, cx, cy, w, h, path):
    img = mpimg.imread(path)
    ih, iw = img.shape[0], img.shape[1]
    aspect = iw / ih
    if w / h > aspect:
        w = h * aspect
    else:
        h = w / aspect
    ext = [cx - w / 2, cx + w / 2, cy - h / 2, cy + h / 2]
    ax.imshow(img, extent=ext, zorder=4, aspect="auto")
    frame = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                            boxstyle="square,pad=0", linewidth=0.8,
                            edgecolor=GRAY_LIGHT, facecolor="none", zorder=5)
    ax.add_patch(frame)


def node_network_icon(ax, cx, cy, w, h, color):
    in_x = cx - w / 3
    hid_x = cx
    out_x = cx + w / 3
    in_y = [cy - h / 3, cy, cy + h / 3]
    hid_y = [cy - h / 2.2, cy - h / 6, cy + h / 6, cy + h / 2.2]
    out_y = [cy - h / 6, cy + h / 6]
    for y1 in in_y:
        for y2 in hid_y:
            ax.plot([in_x, hid_x], [y1, y2], color=color, lw=0.4, alpha=0.35, zorder=4)
    for y1 in hid_y:
        for y2 in out_y:
            ax.plot([hid_x, out_x], [y1, y2], color=color, lw=0.4, alpha=0.35, zorder=4)
    for y in in_y:
        ax.add_patch(Circle((in_x, y), 0.07, color=BLUE_HDR, zorder=5))
    for y in hid_y:
        ax.add_patch(Circle((hid_x, y), 0.07, color=GOLD_HDR, zorder=5))
    for y in out_y:
        ax.add_patch(Circle((out_x, y), 0.07, color=RED_HDR, zorder=5))


def arrow(ax, x0, y, x1, color):
    a = FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>", mutation_scale=16,
                         linewidth=1.6, color=color, zorder=6)
    ax.add_patch(a)


def build():
    fig, ax = plt.subplots(figsize=(13.0, 7.3))
    ax.set_xlim(0, 19)
    ax.set_ylim(0, 10.6)
    ax.axis("off")

    col_w = 5.6
    gap = 0.55
    xs = [col_w / 2 + 0.3, col_w / 2 + 0.3 + col_w + gap, col_w / 2 + 0.3 + 2 * (col_w + gap)]
    top = 9.9
    card_h = 8.7
    cy = top - card_h / 2 - 0.1

    for cx, color in zip(xs, [BLUE_HDR, GOLD_HDR, RED_HDR]):
        shadow_card(ax, cx, cy, col_w, card_h, color)

    arrow(ax, xs[0] + col_w / 2, cy, xs[1] - col_w / 2, "#888888")
    arrow(ax, xs[1] + col_w / 2, cy, xs[2] - col_w / 2, "#888888")

    cx = xs[0]
    header(ax, cx, top, col_w, "INPUT", BLUE_HDR)
    named_box(ax, cx - 1.2, top - 1.1, 2.1, 0.55, "Materials Project", BLUE_HDR)
    body_text(ax, cx - 1.2, top - 1.5, "DFT, PBE/PBE+U", fontsize=7.2, color="#555555")
    named_box(ax, cx + 1.2, top - 1.1, 2.1, 0.55, "JARVIS-DFT", RED_HDR)
    body_text(ax, cx + 1.2, top - 1.5, "DFT, OptB88vdW", fontsize=7.2, color="#555555")
    divider(ax, cx, top - 1.9, col_w)
    inset_image(ax, cx, top - 3.6, col_w - 0.5, 2.6, FIG / "fig1_dataset_overview.png")
    divider(ax, cx, top - 5.0, col_w)
    body_text(ax, cx, top - 5.45, "12,026 compounds\nused in the benchmark",
              fontsize=9.2, fontweight="bold")
    divider(ax, cx, top - 5.9, col_w)
    body_text(ax, cx, top - 6.9,
              "Independently computed dielectric constants:\ntotal, electronic and ionic components,\ndeduplicated and composition-matched\nacross both databases.",
              fontsize=8.0)

    cx = xs[1]
    header(ax, cx, top, col_w, "METHOD", GOLD_HDR)
    node_network_icon(ax, cx, top - 1.3, col_w - 1.6, 1.3, GOLD_HDR)
    body_text(ax, cx, top - 2.2, "19 composition-only ML model families\n(trees, boosting, kernel, linear, neural)",
              fontsize=7.8)
    divider(ax, cx, top - 2.7, col_w)
    body_text(ax, cx, top - 3.2, "Best $R^2=0.581$, lowest MAE$=0.140$\n(random forest, in-distribution)",
              fontsize=9.0, fontweight="bold")
    divider(ax, cx, top - 3.7, col_w)
    body_text(ax, cx, top - 4.1,
              "Trained on one database, evaluated\nzero-shot on the other, both directions",
              fontsize=7.8)
    inset_image(ax, cx, top - 6.0, col_w - 0.5, 3.0, FIG / "fig3_crossdb_transfer_summary.png")
    divider(ax, cx, top - 7.6, col_w)
    body_text(ax, cx, top - 8.1,
              "Plus sensitivity, SHAP, bias-variance,\nuncertainty and leave-family-out diagnostics",
              fontsize=7.6)

    cx = xs[2]
    header(ax, cx, top, col_w, "DISCOVERY", RED_HDR)
    body_text(ax, cx, top - 0.85,
              "$R^2$ falls from 0.58 (in-distribution)\nto 0.22 (cross-database transfer)",
              fontsize=9.3, fontweight="bold")
    divider(ax, cx, top - 1.3, col_w)
    inset_image(ax, cx, top - 2.55, col_w - 0.6, 2.2, FIG / "fig4_functional_mismatch_bandgap.png")
    body_text(ax, cx, top - 4.175,
              "Near-metallic compounds: 9.6% of the test\nset, 27% of the error \u2014 almost entirely bias,\nnot variance (99% of MSE)",
              fontsize=7.6)
    divider(ax, cx, top - 4.7, col_w)
    inset_image(ax, cx, top - 5.95, col_w - 0.6, 2.2, FIG / "fig10_leave_family_out.png")
    body_text(ax, cx, top - 7.575,
              "Unseen chemistry is hard even within one\ndatabase: holding out a whole anion family\nalready costs up to 0.30 in $R^2$",
              fontsize=7.6)

    ribbon = FancyBboxPatch((0.3, 0.15), 18.4, 0.85, boxstyle="round,pad=0,rounding_size=0.1",
                             linewidth=0, facecolor=NAVY, zorder=3)
    ax.add_patch(ribbon)
    ax.text(9.5, 0.57,
            "Dielectric-constant ML does not transfer cleanly across independently computed databases",
            ha="center", va="center", fontsize=11.5, color="white", fontweight="bold", zorder=4)

    outer = FancyBboxPatch((0.08, 0.08), 18.84, 10.44, boxstyle="square,pad=0",
                            linewidth=1.3, edgecolor="black", facecolor="none", zorder=1000)
    ax.add_patch(outer)

    fig.savefig(FIG / "graphical_abstract_Version1.png", dpi=280, bbox_inches="tight")
    fig.savefig(FIG / "graphical_abstract_Version1.pdf", bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    build()
    print("done")
