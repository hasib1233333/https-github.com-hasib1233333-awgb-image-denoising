"""Choice of the fusion weight on the validation images."""

import json
import glob
from multiprocessing import Pool
from tune_filters import fs, S, psnr
from methods import *


def work(a):
    i, f = a
    x = cv2.imread(f, 0).astype(float)
    R = {}
    for s in S:
        y = clip(x + np.random.RandomState(7000 + 10 * i + s).randn(*x.shape) * s)
        h = sigma_mad(y)
        W = {
            "db4": bayes(y, h, "db4", 3),
            "sym8": bayes(y, h, "sym8", 3),
            "db4x4": cyclespin(y, h, "db4", 3, 2),
            "sym8x4": cyclespin(y, h, "sym8", 3, 2),
            "sym8x16": cyclespin(y, h, "sym8", 3, 4),
        }
        B = {
            f"{k}/{ss}": bilateral(y, k * h, ss, 9)
            for k in (2.2, 2.5, 3.0, 3.5, 4.0)
            for ss in (1.5, 2.0, 3.0)
        }
        for wn, w in W.items():
            R[(f"{wn}|alone", s)] = psnr(x, w)
            e = edge_density(w)
            pc = norm_pct(e)
            M = {"sobel": pc, "inv": 1 - pc}
            for c in (0.3, 0.4, 0.5, 0.6, 0.7):
                M[f"u{c}"] = c
            for lo in (0.2, 0.3, 0.4, 0.5):
                for hi in (0.7, 0.8, 0.9, 1.0):
                    M[f"aff{lo}-{hi}"] = lo + (hi - lo) * pc
            for c in (1.0, 2.0, 4.0, 8.0):
                M[f"snr{c}"] = e / (e + c * h)
            v = uniform_filter(w * w, 7) - uniform_filter(w, 7) ** 2
            M["var"] = norm_pct(v, 10, 90)
            for bn, b in B.items():
                if wn == "db4":
                    R[(f"bil|{bn}", s)] = psnr(x, b)
                for mn, m in M.items():
                    R[(f"{wn}|{bn}|{mn}", s)] = psnr(x, w + m * (b - w))
                d = b - w
                R[(f"{wn}|{bn}|oracle", s)] = psnr(
                    x, w + np.clip((x - w) * d / np.maximum(d * d, 1e-12), 0, 1) * d
                )
                R[(f"{wn}|{bn}|oracle7", s)] = psnr(
                    x,
                    w
                    + np.clip(
                        uniform_filter((x - w) * d, 7)
                        / np.maximum(uniform_filter(d * d, 7), 1e-12),
                        0,
                        1,
                    )
                    * d,
                )
    return R


if __name__ == "__main__":
    with Pool(2) as p:
        A = p.map(work, list(enumerate(fs)), chunksize=5)
    ks = sorted({k[0] for k in A[0]})
    T = {k: [float(np.mean([a[(k, s)] for a in A])) for s in S] for k in ks}
    json.dump(T, open("../results/tuning_fusion.json", "w"), indent=1)
    sh = lambda k: print(f"{k:28s}", np.round(T[k], 2), round(float(np.mean(T[k])), 3))
    for k in ks:
        if k.endswith("alone"):
            sh(k)
    for w in ("db4", "sym8", "sym8x4", "sym8x16"):
        print("--", w)
        for k in sorted(
            [k for k in ks if k.startswith(w + "|") and "oracle" not in k],
            key=lambda k: -np.mean(T[k]),
        )[:6]:
            sh(k)
        for m in ("sobel", "u0.5", "var", "inv"):
            sh(
                max(
                    [k for k in ks if k.startswith(w + "|") and k.endswith("|" + m)],
                    key=lambda k: np.mean(T[k]),
                )
            )
    for m in ("sobel", "u0.5", "oracle", "oracle7"):
        sh("db4|2.2/3.0|" + m)
