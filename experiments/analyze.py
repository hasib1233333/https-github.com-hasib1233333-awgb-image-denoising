"""Averages, paired Wilcoxon tests with Holm correction, and confidence intervals."""

import json
import numpy as np
import collections
from scipy import stats

L = lambda f: json.load(open("../results/" + f))


def agg(rows, idx):
    d = collections.defaultdict(list)
    for n, s, t, R, X in rows:
        for m, v in R.items():
            d[(n, s, m)].append(v[idx])
    return {k: float(np.mean(v)) for k, v in d.items()}


def load(kind):
    rows = L(f"rev_{kind}.json")
    P, Q = agg(rows, 0), agg(rows, 1)
    if kind == "gray":
        import os

        if os.path.exists("../results/rev_hybrids.json"):
            h = L("rev_hybrids.json")
            P.update(agg(h, 0))
            Q.update(agg(h, 1))
        o = L("bm3d_gray_paper.json")
        for k, v in o.items():
            d, f = k.split("_", 1)
            for s in (15, 25, 50):
                P[(f"{d}/{f}.png", s, "BM3D")] = v[str(s)]["BM3D"]["psnr_mean"]
                Q[(f"{d}/{f}.png", s, "BM3D")] = v[str(s)]["BM3D"]["ssim_mean"]
    if kind == "color":
        for k, v in L("bm3d_color_paper.json").items():
            d, f = k.split("_", 1)
            e = ".png" if d == "Kodak24" else ".tif"
            for s in (15, 25, 50):
                P[(f"{d}/{f}{e}", s, "BM3D")] = v[str(s)]["BM3D"]["psnr_mean"]
                Q[(f"{d}/{f}{e}", s, "BM3D")] = v[str(s)]["BM3D"]["ssim_mean"]
    if kind == "real":
        b = L("rev_bm3d_real.json")
        P.update(agg(b, 0))
        Q.update(agg(b, 1))
    return rows, P, Q


def table(P, Q, ms, sets, sig):
    for m in ms:
        print(
            f"{m:16s}",
            " ".join(
                f"{np.mean([v for k,v in P.items() if k[2]==m and k[0].startswith(d) and k[1]==s]):6.2f}/{np.mean([v for k,v in Q.items() if k[2]==m and k[0].startswith(d) and k[1]==s]):.3f}"
                for d in sets
                for s in sig
            ),
        )


def paired(P, a, b, s, names):
    return np.array([P[(n, s, a)] - P[(n, s, b)] for n in names])


def holm(p):
    p = np.array(p)
    o = np.argsort(p)
    r = np.empty(len(p))
    c = 0
    for i, j in enumerate(o):
        c = max(c, min(1, (len(p) - i) * p[j]))
        r[j] = c
    return r


if __name__ == "__main__":
    import sys

    for kind, sets, sig in (
        ("gray", ("Set12", "BSD68"), (15, 25, 50)),
        ("color", ("Kodak24", "McMaster"), (15, 25, 50)),
        ("real", ("PolyU",), (0,)),
    ):
        if len(sys.argv) > 1 and kind not in sys.argv[1:]:
            continue
        rows, P, Q = load(kind)
        ms = list(dict.fromkeys(k[2] for k in P))
        print("=====", kind)
        table(P, Q, ms, sets, sig)
        names = sorted({k[0] for k in P})
        for s in sig:
            bs = [m for m in ms if m not in ("AWGB", "Noisy") and "oracle" not in m]
            W = []
            for b in bs:
                d = paired(P, "AWGB", b, s, names)
                W.append((b, d, stats.wilcoxon(d).pvalue))
            hp = holm([w[2] for w in W])
            print("sigma", s, "n", len(names))
            for (b, d, p), q in zip(W, hp):
                ci = stats.t.interval(0.95, len(d) - 1, d.mean(), stats.sem(d))
                print(
                    f"  {b:16s} {d.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] win {100*(d>0).mean():.0f}% pHolm {q:.1e}"
                )
        if kind == "gray":
            for s in sig:
                X = [r[4] for r in rows if r[1] == s]
                print(s, {k: round(float(np.mean([x[k] for x in X])), 3) for k in X[0]})
        if kind == "real":
            X = [r[4] for r in rows]
            print(
                "sigma_hat",
                np.mean([x["sigma"] for x in X]),
                "rms",
                np.mean([x["rms"] for x in X]),
            )
