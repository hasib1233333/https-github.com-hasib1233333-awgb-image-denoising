"""All free constants are chosen here on 100 Train400 images (disjoint from every test set)."""

import sys
import json
import glob
import itertools
from multiprocessing import Pool
from methods import *

fs = sorted(glob.glob("../data/Train400/*.png"))
idx = np.random.RandomState(2027).permutation(400)[:100]
fs = [fs[i] for i in idx]
S = [15, 25, 50]
psnr = lambda x, o: 10 * np.log10(255**2 / np.mean((x - clip(o)) ** 2))


def work(a):
    i, f = a
    x = cv2.imread(f, 0).astype(float)
    R = {}
    for s in S:
        y = clip(x + np.random.RandomState(7000 + 10 * i + s).randn(*x.shape) * s)
        h = sigma_mad(y)

        def rec(n, o):
            R[(n, s)] = psnr(x, o)

        R[("sig", s)] = h
        for wl in ("haar", "db2", "db4", "sym4", "sym8", "bior4.4"):
            for L in (2, 3, 4):
                rec(f"wav {wl} {L}", bayes(y, h, wl, L))
        for d in (5, 7, 9):
            for ss in (1.0, 1.5, 2.0, 3.0, 5.0):
                for k in (1.5, 2.0, 2.2, 2.5, 3.0, 3.5, 4.0):
                    rec(f"bil {d} {ss} {k}", bilateral(y, k * h, ss, d))
        for k in (0.5, 0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.2):
            rec(f"nlm {k}", nlm(y, k * h))
        for r in (1, 2, 3, 4):
            for k in (0.8, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
                rec(f"gf {r} {k}", guided(y, (k * h) ** 2, r))
        for k in (0.4, 0.6, 0.7, 0.8, 0.9, 1.0, 1.2):
            rec(f"tv {k}", tv(y, k * h))
        for k in (2.4, 2.7, 3.0, 3.3):
            rec(f"dct {k}", dct_denoise(y, h, k))
    return R


if __name__ == "__main__":
    with Pool(2) as p:
        A = p.map(work, list(enumerate(fs)), chunksize=5)
    ks = sorted({k[0] for k in A[0]})
    T = {k: [float(np.mean([a[(k, s)] for a in A])) for s in S] for k in ks}
    json.dump(T, open("../results/tuning.json", "w"), indent=1)
    print("sigma_hat", T["sig"])
    for g in ("wav", "bil", "nlm", "gf", "tv", "dct"):
        q = sorted(
            [
                (np.mean(v), k, np.round(v, 2))
                for k, v in T.items()
                if k.split()[0] == g
            ],
            key=lambda t: -t[0],
        )
        print(g, [(round(float(a), 3), k, v.tolist()) for a, k, v in q[:4]])
    print("submitted bil", T["bil 9 3.0 2.2"], "submitted wav", T["wav db4 3"])
