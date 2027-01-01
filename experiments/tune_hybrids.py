"""Constants of MRBF and GBFMNT on the validation images."""

import json
from multiprocessing import Pool
from tune_filters import fs, S, psnr
from methods import *

P = [
    ("mrbf", dict(k=k, L=L, rk=rk, ss=ss))
    for k in (0.4, 0.6, 0.8, 1.0, 1.2)
    for L in (1, 2)
    for rk in (0.4, 0.5, 0.6)
    for ss in (0.8, 1.0, 1.25, 1.5)
] + [("gbfmnt", dict(k=k, ss=ss)) for k in (3.0, 4.0, 5.0) for ss in (2.5, 3.5, 5.0)]


def work(a):
    i, f = a
    x = cv2.imread(f, 0).astype(float)
    R = []
    for s in S:
        y = clip(x + np.random.RandomState(7000 + 10 * i + s).randn(*x.shape) * s)
        h = sigma_mad(y)
        R.append([psnr(x, globals()[n](y, h, **p)) for n, p in P])
    return R


if __name__ == "__main__":
    with Pool(2) as p:
        A = np.mean(p.map(work, list(enumerate(fs)), chunksize=5), 0)
    for n in ("mrbf", "gbfmnt"):
        I = sorted(
            [i for i in range(len(P)) if P[i][0] == n], key=lambda i: -A[:, i].mean()
        )[:4]
        for i in I:
            print(P[i], A[:, i].round(2), A[:, i].mean().round(3))
    json.dump(
        [[*p, A[:, i].tolist()] for i, p in enumerate(P)],
        open("../results/tuning_hybrids.json", "w"),
    )
