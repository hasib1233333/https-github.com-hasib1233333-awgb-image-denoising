"""Figs. 2-5 of the paper, written to ../figures/."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import sys
from benchmark import *
from analyze import load
from matplotlib.patches import Rectangle

plt.rcParams.update(
    {
        "font.family": "serif",
        "font.serif": ["STIXGeneral"],
        "mathtext.fontset": "stix",
        "pdf.fonttype": 42,
        "font.size": 8,
        "axes.linewidth": 0.6,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.direction": "in",
        "ytick.direction": "in",
    }
)
O = "../figures/"
mm = 1 / 25.4
NM = {
    "Bilateral": "Bilateral ($\\hat\\sigma$)",
    "NLM": "NLM ($\\hat\\sigma$)",
    "Guided": "Guided ($\\hat\\sigma$)",
    "Wavelet": "BayesShrink $I_w$",
    "Bilateral-Ib": "Bilateral $I_b$",
    "CycleSpin": "Cycle spinning",
    "DnCNN-B": "DnCNN-B",
    "AWGB-v1": "first version",
}


def save(f, n):
    f.savefig(O + n + ".pdf", dpi=600, bbox_inches="tight", pad_inches=0.02)
    f.savefig(O + n + ".png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(f)


def tradeoff():
    _, P, _ = load("gray")
    C = json.load(open("../results/cost.json"))
    f, ax = plt.subplots(figsize=(110 * mm, 76 * mm))
    off = {
        "Gaussian": (6, -3),
        "Bilateral": (-32, 7),
        "Guided": (-14, -10),
        "Wavelet": (3, -10),
        "Bilateral-Ib": (-42, 1),
        "AWGB-v1": (6, -2),
        "AWGB": (-14, 7),
        "AWGB-S": (-12, 7),
        "MRBF": (-31, -1),
        "GBFMNT": (6, -4),
        "NLM": (6, -5),
        "TV": (6, 2),
        "CycleSpin": (7, -4.5),
        "DCT": (7, -3),
        "SURE-LET": (-12, 6),
        "BLS-GSM": (-14, -11),
        "BM3D": (-12, 6),
        "DnCNN-B": (-14, -11),
        "FFDNet": (-12, -11),
    }
    for m, o in off.items():
        y = np.mean(
            [
                v
                for k, v in P.items()
                if k[2] == m and k[1] == 25 and k[0].startswith("BSD68")
            ]
        )
        x = C[m]["ms_481x321"]
        g = (
            ("#c0392b", "*", 90)
            if m in ("AWGB", "AWGB-S")
            else (
                ("#1f4e79", "s", 20)
                if m in ("DnCNN-B", "FFDNet")
                else ("#555555", "o", 18)
            )
        )
        ax.scatter(x, y, color=g[0], marker=g[1], s=g[2], zorder=3, lw=0)
        ax.annotate(
            NM.get(m, m),
            (x, y),
            xytext=o,
            textcoords="offset points",
            fontsize=7,
            color=g[0],
            fontweight="bold" if m == "AWGB" else None,
        )
    ax.set_xscale("log")
    ax.set_xlim(1.0, 2e4)
    ax.set_ylim(25.4, 29.1)
    ax.set_xlabel("Latency per 481×321 image, one CPU core (ms)")
    ax.set_ylabel("Mean PSNR on BSD68, $\\sigma=25$ (dB)")
    ax.grid(lw=0.3, alpha=0.6)
    for m, c, l in (
        ("o", "#555555", "training-free"),
        ("s", "#1f4e79", "pretrained CNN"),
        ("*", "#c0392b", "proposed"),
    ):
        ax.scatter([], [], marker=m, color=c, label=l, s=22)
    ax.legend(loc="lower right", fontsize=7, frameon=False)
    save(f, "Fig2")


def sens():
    T = json.load(open("../results/sensitivity.json"))
    B = dict(k=2.2, ss=1.5, c=4.0, win=7)
    f, A = plt.subplots(1, 4, figsize=(122 * mm, 40 * mm), sharey=True)
    for a, (q, l) in zip(
        A,
        (
            ("k", "(a) Range factor $k$"),
            ("ss", "(b) Spatial width $\\sigma_s$ (px)"),
            ("c", "(c) Edge constant $c$"),
            ("win", "(d) Window side (px)"),
        ),
    ):
        p = sorted(
            [
                (float(k.split("=")[1]), np.mean(v))
                for k, v in T.items()
                if k.startswith(q + "=")
            ]
            + [(B[q], np.mean(T["base"]))]
        )
        a.plot(*zip(*p), "-o", color="#1f4e79", ms=3, lw=1)
        a.plot(B[q], np.mean(T["base"]), "*", color="#c0392b", ms=9)
        a.set_xlabel(l)
        a.grid(lw=0.3, alpha=0.6)
    A[0].set_ylabel("Validation PSNR (dB)")
    A[0].set_ylim(26.05, 26.85)
    f.tight_layout(w_pad=0.6)
    save(f, "Fig5")


def visual():
    cv = lambda p: cv2.imread(p, 0).astype(float)
    x = cv("../data/Set12/09.png")
    y = clip(x + np.random.RandomState(250000).normal(0, 25, x.shape))
    h = sigma_mad(y)
    M = gray_methods()
    o, w, b, m = awgb(y, h, parts=True)
    n = cnn.ffdnet("ffdnet_gray.pth", 1, 64, 15)
    I = [
        ("Noisy", y),
        ("BayesShrink $I_w$", w),
        ("Bilateral $I_b$", b),
        ("AWGB", o),
        ("SURE-LET", surelet(y, h)),
        ("FFDNet", cnn.run_ffdnet(n, y, h)),
    ]
    r0, c0, S = 60, 290, 128
    f, A = plt.subplots(3, 6, figsize=(122 * mm, 66 * mm))
    for j, (t, q) in enumerate(I):
        q = clip(q)
        p = score(x, q)
        A[0, j].imshow(q, cmap="gray", vmin=0, vmax=255)
        A[0, j].add_patch(Rectangle((c0, r0), S, S, fill=False, ec="#ffd400", lw=0.9))
        A[0, j].set_title(
            t, fontsize=6.8, pad=2.5, color="#c0392b" if t == "AWGB" else "k"
        )
        A[0, j].set_xlabel(f"{p[0]:.2f} / {p[1]:.3f}", fontsize=6.3, labelpad=1.5)
        z = q[r0 : r0 + S, c0 : c0 + S]
        A[1, j].imshow(z, cmap="gray", vmin=0, vmax=255)
        e = np.abs(z - x[r0 : r0 + S, c0 : c0 + S])
        im = A[2, j].imshow(e, cmap="inferno", vmin=0, vmax=40)
        A[2, j].set_xlabel(f"MAE {e.mean():.2f}", fontsize=6.3, labelpad=1.5)
        print(t, p, e.mean())
    for a in A.flat:
        a.set_xticks([])
        a.set_yticks([])
    for i, t in enumerate(("Full image", "Marked crop", "|Error|, 0–40")):
        A[i, 0].set_ylabel(t, fontsize=8)
    f.subplots_adjust(wspace=0.04, hspace=0.2, left=0, right=1, top=1, bottom=0)
    save(f, "Fig3")


def real(i=None):
    from benchmark_real_sigma import mad2

    R = json.load(open("../results/rev_real_sigma.json"))
    N = {
        r[0].split("/")[1]: r[3]["Noisy"][0]
        for r in json.load(open("../results/rev_real.json"))
    }
    g = [q[2]["mad2"]["AWGB"][0] - N[q[0]] for q in R]
    p = glob.glob(
        D + "polyu_dl/*/CroppedImages/" + R[int(np.argsort(g)[len(g) // 2])][0]
    )[0]
    print("median-gain image", p, np.median(g))
    x = cv2.imread(p.replace("_real", "_mean"))[..., ::-1].astype(float)
    y = cv2.imread(p)[..., ::-1].astype(float)
    n = cnn.ffdnet("ffdnet_color.pth", 3, 96, 12)
    h1 = [sigma_mad(y[..., c]) for c in range(3)]
    h2 = [mad2(y[..., c]) for c in range(3)]
    pc = lambda fn, hs: clip(np.stack([fn(y[..., c], hs[c]) for c in range(3)], 2))
    I = [
        ("Noisy", y),
        ("AWGB, lev. 1", pc(awgb, h1)),
        ("AWGB, lev. 2", pc(awgb, h2)),
        ("TV, lev. 2", pc(lambda y, h: tv(y, 0.8 * h), h2)),
        ("FFDNet, lev. 2", clip(cnn.run_ffdnet(n, y, float(np.mean(h2))))),
        ("Reference", x),
    ]
    f, A = plt.subplots(1, 6, figsize=(122 * mm, 25 * mm))
    S = 96
    v = [
        np.std(x[r : r + S, c : c + S])
        for r in range(0, 416, 32)
        for c in range(0, 416, 32)
    ]
    k = int(np.argmax(v))
    r, c = 32 * (k // 13), 32 * (k % 13)
    for a, (t, q) in zip(A, I):
        a.imshow(np.rint(q[r : r + S, c : c + S]).astype(np.uint8))
        a.set_title(
            t, fontsize=6.8, pad=2.5, color="#c0392b" if t[:4] == "AWGB" else "k"
        )
        a.set_xlabel(
            (
                "PSNR / SSIM"
                if t == "Reference"
                else "%.2f / %.3f" % tuple(score(x, q, 2))
            ),
            fontsize=6.3,
            labelpad=1.5,
        )
        a.set_xticks([])
        a.set_yticks([])
    f.subplots_adjust(wspace=0.04, left=0, right=1, top=1, bottom=0)
    save(f, "Fig4")


if __name__ == "__main__":
    tradeoff()
    sens()
    visual()
    real()
