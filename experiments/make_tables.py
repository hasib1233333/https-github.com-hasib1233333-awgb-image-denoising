"""Write the LaTeX tables of the paper to ../tables/ from the stored results."""

import json
import os
from analyze import *

NM = [
    ("Gaussian", "Gaussian"),
    ("Median", "Median"),
    ("Bilateral", r"Bilateral ($\hat\sigma$)"),
    ("Guided", r"Guided filter ($\hat\sigma$)"),
    ("NLM", r"NLM ($\hat\sigma$)"),
    ("TV", "TV (Chambolle)"),
    ("Wavelet", "BayesShrink, $I_w$"),
    ("Bilateral-Ib", "Bilateral branch, $I_b$"),
    ("GBFMNT", "GBFMNT"),
    ("MRBF", "MRBF"),
    ("AWGB", "AWGB"),
    ("AWGB-S", "AWGB-S"),
    None,
    ("CycleSpin", "Cycle spinning (16)"),
    ("DCT", "Sliding DCT"),
    ("SURE-LET", "SURE-LET"),
    ("BLS-GSM", "BLS-GSM"),
    ("BM3D", "BM3D"),
    None,
    ("FFDNet", "FFDNet"),
    ("DnCNN-B", "DnCNN-B"),
]
mean = lambda D, m, d, s: np.mean(
    [v for k, v in D.items() if k[2] == m and k[0].startswith(d) and k[1] == s]
)


def rows(P, Q, cols, skip=(), first=(), low=True):
    have = {k[2] for k in P}
    o = []
    for it in list(first) + NM:
        if it is None:
            if o and o[-1] != "\\midrule":
                o.append("\\midrule")
            continue
        m, l = it
        if m not in have or m in skip:
            continue
        c = [f"{mean(P,m,d,s):.2f} & {mean(Q,m,d,s):.3f}" for d, s in cols]
        l = f"\\textbf{{{l}}}" if m == "AWGB" else l
        o.append(l + " & " + " & ".join(c) + r" \\")
    return "\n".join(o)


def tab(cap, lab, spec, head, body, foot="", sz="\\footnotesize", cs=3.2):
    return (
        f"\\begin{{table}}[!tb]\n\\caption{{{cap}}}\\label{{{lab}}}\n{sz}\n\\setlength{{\\tabcolsep}}{{{cs}pt}}\n\\begin{{tabular}}{{{spec}}}\n\\toprule\n{head}\n\\midrule\n{body}\n\\botrule\n\\end{{tabular}}\n"
        + (f"\\footnotetext{{{foot}}}\n" if foot else "")
        + "\\end{table}"
    )


def sci(x):
    if x >= 1e-3:
        return (
            f"{x:.3f}"
            if x >= 0.1
            else f"${x/10**np.floor(np.log10(x)):.1f}\\times10^{{{int(np.floor(np.log10(x)))}}}$"
        )
    e = int(np.floor(np.log10(x)))
    return f"${x/10**e:.1f}\\times10^{{{e}}}$"


def h2(d):
    return r" & ".join(f"\\multicolumn{{2}}{{c}}{{{x}}}" for x in d)


def stat(P, bs, sig, names):
    out = {}
    for s in sig:
        D = [paired(P, "AWGB", b, s, names) for b in bs]
        hp = holm([stats.wilcoxon(d).pvalue for d in D])
        for b, d, q in zip(bs, D, hp):
            ci = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
            out[(b, s)] = (d.mean(), ci, 100 * (d > 0).mean(), q)
    return out


def main():
    T = {}
    C = json.load(open("../results/cost.json"))
    gr, P, Q = load("gray")
    names = sorted({k[0] for k in P})
    cols = [(d, s) for d in ("Set12", "BSD68") for s in (15, 25, 50)]
    hd = (
        " & "
        + h2(
            [f"Set12, {s}" for s in (15, 25, 50)]
            + [f"BSD68, {s}" for s in (15, 25, 50)]
        )
        + r" \\"
        + "\nMethod"
        + " & PSNR & SSIM" * 6
        + r" \\"
    )
    T["TAB_GRAY"] = tab(
        r"Mean PSNR (dB) and SSIM on grayscale images for $\sigma=15$, 25 and 50. The first block contains methods with run times up to about 100~ms per BSD68 image, the second block slower training-free methods, the third block pretrained CNNs",
        "tab:gray",
        "@{}l*{12}{c}@{}",
        hd,
        rows(P, Q, cols, first=[("Noisy", "Noisy input")]),
        cs=2.0,
    )
    bs = [
        m
        for m in (
            "Bilateral",
            "Guided",
            "NLM",
            "TV",
            "Wavelet",
            "Bilateral-Ib",
            "GBFMNT",
            "MRBF",
            "CycleSpin",
            "DCT",
            "SURE-LET",
            "BLS-GSM",
            "BM3D",
            "FFDNet",
            "DnCNN-B",
        )
    ]
    lab = dict(x for x in NM if x)
    # family for Holm = every comparison reported at that noise level (main table + ablation)
    ab = [
        "Uniform",
        "w:percentile",
        "w:inverse",
        "w:variance",
        "Joint-Ib",
        "Joint-Uniform",
        "Joint-AWGB",
        "AWGB-v1",
    ]
    S = stat(P, bs + ab, (15, 25, 50), names)
    f = (
        lambda b, s: f"${S[(b,s)][0]:+.2f}\\pm{(S[(b,s)][1][1]-S[(b,s)][1][0])/2:.2f}$ & {sci(S[(b,s)][3])}"
    )
    T["TAB_STAT"] = tab(
        r"PSNR of AWGB minus PSNR of the other method (dB), per noise level, over the $n=80$ grayscale images: mean with the half-width of its 95\% confidence interval, and Holm-corrected $p$ value of the Wilcoxon signed-rank test. Positive values favor AWGB",
        "tab:stat",
        "@{}l*{3}{cc}@{}",
        " & "
        + " & ".join(f"\\multicolumn{{2}}{{c}}{{$\\sigma={s}$}}" for s in (15, 25, 50))
        + r" \\"
        + "\nCompared with"
        + " & Difference & $p$" * 3
        + r" \\",
        "\n".join(
            lab[b] + " & " + " & ".join(f(b, s) for s in (15, 25, 50)) + r" \\"
            for b in bs
        ),
        cs=3,
    )
    b25 = lambda m: mean(P, m, "BSD68", 25)
    T["TAB_COST"] = tab(
        r"Run time and peak additional memory on one CPU core, with PSNR on BSD68 at $\sigma=25$. The ratio is the run time relative to AWGB for the $481\times321$ image",
        "tab:cost",
        "@{}lccccc@{}",
        r"Method & $481\times321$ (ms) & $512\times512$ (ms) & Ratio & Memory (MB) & PSNR (dB) \\",
        "\n".join(
            (f"\\textbf{{{l}}}" if m == "AWGB" else l)
            + f" & {t(C[m]['ms_481x321'])} & {t(C[m]['ms_512x512'])} & {t(C[m]['ms_481x321']/C['AWGB']['ms_481x321'],2)} & {C[m]['peak_MB']:.1f} & {b25(m):.2f} \\\\"
            for m, l in sorted(
                [x for x in NM if x], key=lambda q: C[q[0]]["ms_481x321"]
            )
        ),
    )
    AB = [
        ("Wavelet", "$I_w$ only ($w=0$)"),
        ("Bilateral-Ib", "$I_b$ only ($w=1$)"),
        ("Uniform", "Plain average ($w=1/2$)"),
        ("w:percentile", "Percentile map (submitted version)"),
        ("w:inverse", "Inverted percentile map"),
        ("w:variance", "Local-variance map"),
        ("AWGB", "Noise-normalized map, Eq.~(\\ref{eq:w})"),
        None,
        ("AWGB-v1", "Complete filter as first submitted"),
        None,
        ("oracle-const", "Oracle: best constant per image"),
        ("oracle-7x7", "Oracle: best weight per $7\\times7$ window"),
        ("oracle-pixel", "Oracle: best weight per pixel"),
    ]
    T["TAB_ABL"] = tab(
        r"Ablation on the 80 grayscale images: mean PSNR (dB) and SSIM. The rows of the first and third blocks use the same $I_w$ and $I_b$ and differ only in the weight. Oracle weights use the clean image",
        "tab:abl",
        "@{}l*{6}{c}@{}",
        " & "
        + h2([f"$\\sigma={s}$" for s in (15, 25, 50)])
        + r" \\"
        + "\nWeight"
        + " & PSNR & SSIM" * 3
        + r" \\",
        "\n".join(
            (
                "\\midrule"
                if a is None
                else (f"\\textbf{{{a[1]}}}" if a[0] == "AWGB" else a[1])
                + " & "
                + " & ".join(
                    f"{mean(P,a[0],'',s):.2f} & {mean(Q,a[0],'',s):.3f}"
                    for s in (15, 25, 50)
                )
                + r" \\"
            )
            for a in AB
        ),
    )
    X = lambda s, k: np.mean([r[4][k] for r in gr if r[1] == s])
    r_ = []
    for l, k, m in (
        ("Error correlation $\\rho$, self-guided", "rho_self", 3),
        ("Error correlation $\\rho$, joint", "rho_joint", 3),
        ("MSE of $I_w$", "mse_w", 1),
        ("MSE of $I_b$, self-guided", "mse_b", 1),
        ("MSE of $I_b$, joint", "mse_j", 1),
    ):
        r_.append(
            l + " & " + " & ".join(f"{X(s,k):.{m}f}" for s in (15, 25, 50)) + r" \\"
        )
    r_.append("\\midrule")
    for l, m in (
        ("PSNR, plain average, self-guided", "Uniform"),
        ("PSNR, plain average, joint", "Joint-Uniform"),
        ("PSNR, Eq.~(\\ref{eq:w}), self-guided (AWGB)", "AWGB"),
        ("PSNR, Eq.~(\\ref{eq:w}), joint", "Joint-AWGB"),
    ):
        r_.append(
            l
            + " & "
            + " & ".join(f"{mean(P,m,'',s):.2f}" for s in (15, 25, 50))
            + r" \\"
        )
    T["TAB_CORR"] = tab(
        "Error statistics of the two branches and the resulting fusion, mean over the 80 grayscale images. In the joint form the range kernel is computed from $I_w$; all other settings are equal",
        "tab:corr",
        "@{}lccc@{}",
        r" & $\sigma=15$ & $\sigma=25$ & $\sigma=50$ \\",
        "\n".join(r_),
    )
    _, P2, Q2 = load("color")
    cols = [(d, s) for d in ("Kodak24", "McMaster") for s in (15, 25, 50)]
    T["TAB_COLOR"] = tab(
        r"Mean PSNR (dB) and SSIM on color images for $\sigma=15$, 25 and 50",
        "tab:color",
        "@{}l*{12}{c}@{}",
        " & "
        + h2(
            [f"Kodak24, {s}" for s in (15, 25, 50)]
            + [f"McMaster, {s}" for s in (15, 25, 50)]
        )
        + r" \\"
        + "\nMethod"
        + " & PSNR & SSIM" * 6
        + r" \\",
        rows(P2, Q2, cols, first=[("Noisy", "Noisy input")]),
        cs=2.0,
    )
    rr, P3, Q3 = load("real")
    lb = dict(lab, Noisy="Noisy input")
    rows3 = []
    S3 = None
    Z = json.load(open("../results/rev_real_sigma.json"))
    for m in [
        "Noisy",
        "Gaussian",
        "Bilateral",
        "Guided",
        "NLM",
        "TV",
        "Wavelet",
        "Bilateral-Ib",
        "AWGB",
        "CycleSpin",
        "DCT",
        "SURE-LET",
        "BLS-GSM",
        "BM3D",
        "FFDNet",
        "DnCNN-B",
    ]:
        if m in ("CycleSpin", "FFDNet"):
            rows3.append("\\midrule")
        z = lambda t: (
            (lambda v: f"{v[0]:.2f} & {v[1]:.3f}")(np.mean([q[2][t][m] for q in Z], 0))
            if m in Z[0][2][t]
            else "-- & --"
        )
        rows3.append(
            ("\\textbf{AWGB}" if m == "AWGB" else lb[m])
            + f" & {mean(P3,m,'',0):.2f} & {mean(Q3,m,'',0):.3f} & {z('mad2')} & {z('true')} \\\\"
        )
    T["TAB_REAL"] = tab(
        "Real camera noise: mean PSNR (dB) and SSIM on 100 PolyU scenes with three sources for the noise level: the standard estimate of Eq.~(\\ref{eq:mad}), the same rule on the second wavelet level, and the true level computed from the reference. Dashes: no noise input, or not run",
        "tab:real",
        "@{}l*{6}{c}@{}",
        " & "
        + h2(["Level-1 estimate", "Level-2 estimate", "True level"])
        + r" \\"
        + "\nMethod"
        + " & PSNR & SSIM" * 3
        + r" \\",
        "\n".join(rows3),
    )
    os.makedirs("../tables", exist_ok=True)
    for k, v in T.items():
        open(f"../tables/{k.lower()}.tex", "w").write(v + "\n")


def t(x, n=None):
    if n:
        return f"{x:.2f}" if x < 10 else f"{x:.0f}"
    return f"{x:.1f}" if x < 100 else f"{x:.0f}"


if __name__ == "__main__":
    main()
