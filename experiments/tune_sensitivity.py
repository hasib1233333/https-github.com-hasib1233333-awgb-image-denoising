"""Sensitivity of AWGB to each constant (Fig. 5 of the paper)."""

import json
from multiprocessing import Pool
from tune_filters import fs, S, psnr
from methods import *

base = dict(wl="sym8", L=3, d=9, ss=1.5, k=2.2, c=4.0, win=7, n=1)
var = (
    [("k", v) for v in (1.6, 1.8, 2.0, 2.4, 2.6, 2.8, 3.0, 3.5)]
    + [("ss", v) for v in (1.0, 1.25, 1.75, 2.0, 2.5, 3.0)]
    + [("d", v) for v in (5, 7, 11)]
    + [("c", v) for v in (0, 0.5, 1.0, 2.0, 3.0, 5.0, 6.0, 8.0, 12.0, 16.0)]
    + [("win", v) for v in (1, 3, 5, 9, 11, 15)]
    + [("wl", v) for v in ("haar", "db2", "db4", "sym4", "bior4.4")]
    + [("L", v) for v in (2, 4)]
)


def awgb(y, h, p):
    w = (
        bayes(y, h, p["wl"], p["L"])
        if p["n"] == 1
        else cyclespin(y, h, p["wl"], p["L"], p["n"])
    )
    b = bilateral(y, p["k"] * h, p["ss"], p["d"])
    e = edge_density(w, p["win"])
    m = e / (e + p["c"] * h + 1e-9)
    return w + m * (b - w)


grid = [
    dict(base, n=n, k=k, ss=ss, c=c)
    for n in (1, 2)
    for k in (2.0, 2.2, 2.5, 2.8)
    for ss in (1.5, 2.0, 3.0)
    for c in (2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0)
]


def work(a):
    i, f = a
    x = cv2.imread(f, 0).astype(float)
    R = {}
    for s in S:
        y = clip(x + np.random.RandomState(7000 + 10 * i + s).randn(*x.shape) * s)
        h = sigma_mad(y)
        R[("base", s)] = psnr(x, awgb(y, h, base))
        for q, v in var:
            R[(f"{q}={v}", s)] = psnr(x, awgb(y, h, dict(base, **{q: v})))
        for p in grid:
            R[(f"grid n{p['n']} k{p['k']} ss{p['ss']} c{p['c']}", s)] = psnr(
                x, awgb(y, h, p)
            )
    return R


if __name__ == "__main__":
    with Pool(2) as p:
        A = p.map(work, list(enumerate(fs)), chunksize=5)
    ks = list(dict.fromkeys(k[0] for k in A[0]))
    T = {k: [float(np.mean([a[(k, s)] for a in A])) for s in S] for k in ks}
    json.dump(T, open("../results/sensitivity.json", "w"), indent=1)
    sh = lambda k: print(f"{k:26s}", np.round(T[k], 2), round(float(np.mean(T[k])), 3))
    for k in ks:
        if "grid" not in k:
            sh(k)
    for n in "12":
        print("--")
        [
            sh(k)
            for k in sorted(
                [k for k in ks if f"grid n{n}" in k], key=lambda k: -np.mean(T[k])
            )[:6]
        ]
