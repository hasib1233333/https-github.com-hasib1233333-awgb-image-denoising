"""Fig. 1 - data flow exactly as Algorithm 1. Vector PDF, 122 mm wide (print size), text >= 7 pt at print size."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import cv2
from matplotlib.patches import FancyBboxPatch, Rectangle
from benchmark import awgb
from methods import *

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "font.size": 8,
    }
)
x = cv2.imread("../data/Set12/01.png", 0).astype(float)
y = clip(x + np.random.RandomState(250000).normal(0, 25, x.shape))
h = sigma_mad(y)
o, w, b, m = awgb(y, h, parts=True)
W, H = 122, 84
fig = plt.figure(figsize=(W / 25.4, H / 25.4))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
K = "#222222"
BL = "#1f4e79"
OR = "#a5501a"
GR = "#2e6b3a"


def im(a, cx, cy, t, s=20, cmap="gray", vm=255, c=K):
    ax.imshow(
        a,
        cmap=cmap,
        vmin=0,
        vmax=vm,
        extent=(cx - s / 2, cx + s / 2, cy - s / 2, cy + s / 2),
        zorder=3,
        interpolation="lanczos",
    )
    ax.add_patch(
        Rectangle((cx - s / 2, cy - s / 2), s, s, fill=False, ec=c, lw=0.9, zorder=4)
    )
    ax.text(cx, cy - s / 2 - 1.2, t, ha="center", va="top", fontsize=8, color=c)


def box(cx, cy, bw, bh, t, c):
    ax.add_patch(
        FancyBboxPatch(
            (cx - bw / 2, cy - bh / 2),
            bw,
            bh,
            boxstyle="round,pad=0,rounding_size=1",
            fc="white",
            ec=c,
            lw=1,
            zorder=3,
        )
    )
    ax.text(
        cx, cy, t, ha="center", va="center", fontsize=7.4, zorder=5, linespacing=1.25
    )


def path(p, c=K, ls="-"):
    p = np.array(p, float)
    if len(p) > 2:
        ax.plot(
            p[:-1, 0], p[:-1, 1], color=c, lw=1, ls=ls, solid_capstyle="butt", zorder=2
        )
    ax.annotate(
        "",
        xy=p[-1],
        xytext=p[-2],
        arrowprops=dict(
            arrowstyle="-|>",
            color=c,
            lw=1,
            ls=ls,
            shrinkA=0,
            shrinkB=0,
            mutation_scale=8,
        ),
        zorder=2,
    )


ax.set_aspect("auto")
yt, ym, yb = 68.5, 44, 17.5
S = 16.5
im(y, 8.9, ym, "Noisy input $I_n$", S)
box(30, ym, 19.5, 13.5, "Noise level $\\hat\\sigma$\n(MAD)\nEq. (2)", K)
box(30, yt, 19.5, 13.5, "BayesShrink\nsym8, $L=3$\nEqs. (3)–(4)", BL)
box(30, yb, 19.5, 13.5, "Bilateral\n$\\sigma_r=2.2\\,\\hat\\sigma$\nEqs. (5)–(6)", OR)
im(w, 52.5, yt, "Wavelet $I_w$", S, c=BL)
im(b, 52.5, yb, "Bilateral $I_b$", S, c=OR)
box(68.5, ym, 18, 13.5, "Edge density\nof $I_w$, $\\hat\\sigma$\nEqs. (7)–(8)", GR)
im(m, 88, ym, "Weight $w$", S, cmap="viridis", vm=1, c=GR)
box(88, yt, 16, 8, "$(1-w)\\,I_w$", BL)
box(88, yb, 16, 8, "$w\\,I_b$", OR)
cx = 101.5
ax.add_patch(plt.Circle((cx, ym), 2.3, fc="white", ec=K, lw=1, zorder=3))
ax.text(cx, ym, "$+$", ha="center", va="center", fontsize=10, zorder=5)
im(o, 113.2, ym, "Output $I_{\\mathrm{out}}$\nEq. (9)", S)
e = S / 2
j = 18.6
path([(8.9 + e, ym), (20.25, ym)])
path([(j, ym), (j, yt), (20.25, yt)])
path([(j, ym), (j, yb), (20.25, yb)])
ax.plot(j, ym, "o", ms=2.4, color=K, zorder=5)
path([(30, ym + 6.75), (30, yt - 6.75)], ls="--")
path([(30, ym - 6.75), (30, yb + 6.75)], ls="--")
path([(39.75, ym), (59.5, ym)], ls="--")
ax.text(31, (yt + ym) / 2, "$\\hat\\sigma$", fontsize=8, va="center")
ax.text(31, (yb + ym) / 2, "$\\hat\\sigma$", fontsize=8, va="center")
ax.text(47, ym + 1, "$\\hat\\sigma$", fontsize=8)
path([(39.75, yt), (52.5 - e, yt)], BL)
path([(39.75, yb), (52.5 - e, yb)], OR)
path([(52.5 + e, yt), (80, yt)], BL)
path([(68.5, yt), (68.5, ym + 6.75)], BL)
ax.plot(68.5, yt, "o", ms=2.4, color=BL, zorder=5)
path([(52.5 + e, yb), (80, yb)], OR)
path([(77.5, ym), (88 - e, ym)], GR)
path([(88, ym + e), (88, yt - 4)], GR)
path([(88, ym - e - 5.2), (88, yb + 4)], GR)
path([(96, yt), (cx, yt), (cx, ym + 2.3)], BL)
path([(96, yb), (cx, yb), (cx, ym - 2.3)], OR)
path([(cx + 2.3, ym), (113.2 - e, ym)])
ax.plot([3, 9], [3.5, 3.5], color=K, lw=1)
ax.text(10.2, 3.5, "image data", va="center", fontsize=7.5)
ax.plot([30, 36], [3.5, 3.5], color=K, lw=1, ls="--")
ax.text(37.2, 3.5, "noise level $\\hat\\sigma$", va="center", fontsize=7.5)
ca = fig.add_axes([62 / W, 2.9 / H, 16 / W, 1.5 / H])
ca.imshow(np.linspace(0, 1, 64)[None], cmap="viridis", aspect="auto")
ca.set_xticks([])
ca.set_yticks([])
ax.text(61, 3.5, "$w$:  0", ha="right", va="center", fontsize=7.5)
ax.text(79, 3.5, "1", va="center", fontsize=7.5)
fig.savefig("../figures/Fig1.pdf", dpi=600)
fig.savefig("../figures/Fig1.png", dpi=400)
