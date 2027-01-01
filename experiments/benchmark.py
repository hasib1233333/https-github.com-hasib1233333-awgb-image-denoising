"""Main test runs. Usage: python benchmark.py gray|color|real"""

import sys
import json
import glob
import os
from multiprocessing import Pool
from methods import *
import cnn
import torch
from skimage.metrics import structural_similarity as ssim

D = "../data/"


def awgb(y, h, n=1, c=4.0, parts=False):
    w = bayes(y, h, "sym8", 3) if n == 1 else cyclespin(y, h, "sym8", 3, n)
    b = bilateral(y, 2.2 * h, 1.5, 7)
    e = edge_density(w, 7)
    m = e / (e + c * h + 1e-9)
    o = w + m * (b - w)
    return (o, w, b, m) if parts else o


def old(y, h, parts=False):
    w = bayes(y, h, "db4", 3)
    b = bilateral(y, float(np.clip(2.2 * h, 10, 90)), 3.0, 9)
    m = norm_pct(edge_density(w, 7))
    o = w + m * (b - w)
    return (o, w, b, m) if parts else o


def gray_methods():
    return {
        "Gaussian": lambda y, h: gaussian(y),
        "Median": lambda y, h: median(y),
        "Bilateral-fixed": lambda y, h: bilateral(y, 40, 5, 9),
        "NLM-fixed": lambda y, h: nlm(y, 12),
        "Bilateral": lambda y, h: bilateral(y, 3 * h, 1.5, 9),
        "Guided": lambda y, h: guided(y, (2.5 * h) ** 2, 1),
        "NLM": lambda y, h: nlm(y, 0.9 * h),
        "TV": lambda y, h: tv(y, 0.8 * h),
        "CycleSpin": lambda y, h: cyclespin(y, h, "sym8", 3, 4),
        "DCT": lambda y, h: dct_denoise(y, h, 2.7),
        "SURE-LET": surelet,
        "BLS-GSM": blsgsm,
        "AWGB-v1": old,
        "AWGB-S": lambda y, h: awgb(y, h, 2, 8.0),
    }


def score(x, o, ax=None):
    o = clip(o)
    return [
        float(10 * np.log10(255**2 / np.mean((x - o) ** 2))),
        float(ssim(x, o, data_range=255, channel_axis=ax)),
    ]


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


N = {}


def nets(c):
    if c not in N:
        N[c] = dict(
            d=cnn.dncnn(
                "dncnn_color_blind.pth" if c else "dncnn_gray_blind.pth",
                3 if c else 1,
                20,
            ),
            f=(
                cnn.ffdnet("ffdnet_color.pth", 3, 96, 12)
                if c
                else cnn.ffdnet("ffdnet_gray.pth", 1, 64, 15)
            ),
        )
    return N[c]


def gray(a):
    name, f, s, t = a
    x = cv2.imread(f, 0).astype(float)
    y = np.clip(x + np.random.RandomState(10000 * s + t).normal(0, s, x.shape), 0, 255)
    h = sigma_mad(y)
    R = {"Noisy": score(x, y)}
    X = {"sigma": h}
    for k, fn in gray_methods().items():
        R[k] = score(x, fn(y, h))
    o, w, b, m = awgb(y, h, parts=True)
    R["AWGB"] = score(x, o)
    R["Wavelet"] = score(x, w)
    R["Bilateral-Ib"] = score(x, b)
    R["Uniform"] = score(x, 0.5 * (w + b))
    d = b - w
    pc = norm_pct(edge_density(w, 7))
    v = uniform_filter(w * w, 7) - uniform_filter(w, 7) ** 2
    R["w:percentile"] = score(x, w + pc * d)
    R["w:inverse"] = score(x, w + (1 - pc) * d)
    R["w:variance"] = score(x, w + norm_pct(v, 10, 90) * d)
    R["oracle-const"] = score(
        x, w + np.clip(np.sum((x - w) * d) / np.sum(d * d), 0, 1) * d
    )
    R["oracle-7x7"] = score(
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
    R["oracle-pixel"] = score(
        x, w + np.clip((x - w) * d / np.maximum(d * d, 1e-12), 0, 1) * d
    )
    j = joint_bilateral(y, w, 2.2 * h, 1.5, 7)
    R["Joint-Ib"] = score(x, j)
    R["Joint-Uniform"] = score(x, 0.5 * (w + j))
    R["Joint-AWGB"] = score(x, w + m * (j - w))
    X.update(
        rho_self=corr(w - x, b - x),
        rho_joint=corr(w - x, j - x),
        mse_w=float(np.mean((w - x) ** 2)),
        mse_b=float(np.mean((b - x) ** 2)),
        mse_j=float(np.mean((j - x) ** 2)),
        mse_u=float(np.mean((0.5 * (w + b) - x) ** 2)),
        mbar=float(m.mean()),
    )
    ow = old(y, h, True)
    g2 = joint_bilateral(y, ow[1], 2.2 * h, 3.0, 9)
    X.update(
        v1_rho_self=corr(ow[1] - x, ow[2] - x),
        v1_rho_joint=corr(ow[1] - x, g2 - x),
        v1_mse_w=float(np.mean((ow[1] - x) ** 2)),
        v1_mse_b=float(np.mean((ow[2] - x) ** 2)),
        v1_mse_j=float(np.mean((g2 - x) ** 2)),
    )
    n = nets(False)
    R["DnCNN-B"] = score(x, cnn.run_dncnn(n["d"], y))
    R["FFDNet"] = score(x, cnn.run_ffdnet(n["f"], y, h))
    return [name, s, t, R, X]


def col(a):
    name, f, s, t = a
    if s:
        x = cv2.imread(f)[..., ::-1].astype(float)
        y = np.clip(
            x + np.random.RandomState(10000 * s + t).normal(0, s, x.shape), 0, 255
        )
    else:
        x = cv2.imread(f.replace("_real", "_mean"))[..., ::-1].astype(float)
        y = cv2.imread(f)[..., ::-1].astype(float)
    hs = [sigma_mad(y[..., c]) for c in range(3)]
    R = {"Noisy": score(x, y, 2)}
    pc = lambda fn: np.stack([fn(y[..., c], hs[c]) for c in range(3)], 2)
    M = gray_methods()
    M["AWGB"] = awgb
    M["Wavelet"] = lambda y, h: bayes(y, h, "sym8", 3)
    M["Bilateral-Ib"] = lambda y, h: bilateral(y, 2.2 * h, 1.5, 7)
    M["Uniform"] = lambda y, h: 0.5 * (
        bayes(y, h, "sym8", 3) + bilateral(y, 2.2 * h, 1.5, 7)
    )
    for k, fn in M.items():
        R[k] = score(x, pc(fn), 2)
    n = nets(True)
    R["DnCNN-B"] = score(x, cnn.run_dncnn(n["d"], y), 2)
    R["FFDNet"] = score(x, cnn.run_ffdnet(n["f"], y, float(np.mean(hs))), 2)
    return [name, s, t, R, {"sigma": hs, "rms": float(np.sqrt(np.mean((x - y) ** 2)))}]


if __name__ == "__main__":
    KIND = sys.argv[1]
    if KIND == "gray":
        J = [
            (d + "/" + os.path.basename(f), f, s, t)
            for d in ("Set12", "BSD68")
            for f in sorted(glob.glob(D + d + "/*.png"))
            for s in (15, 25, 50)
            for t in range(3)
        ]
        fn = gray
    if KIND == "color":
        J = [
            (d + "/" + os.path.basename(f), f, s, t)
            for d in ("Kodak24", "McMaster")
            for f in sorted(glob.glob(D + d + "/*"))
            for s in (15, 25, 50)
            for t in range(1)
        ]
        fn = col
    if KIND == "real":
        J = [
            ("PolyU/" + os.path.basename(f), f, 0, 0)
            for f in sorted(glob.glob(D + "polyu_dl/*/CroppedImages/*_real.JPG"))
        ]
        fn = col
    print(len(J), flush=True)
    out = []
    with Pool(2) as p:
        for i, r in enumerate(p.imap(fn, J)):
            out.append(r)
            if i % 20 == 0:
                print(i, flush=True)
                json.dump(out, open(f"../results/rev_{KIND}.json", "w"))
    json.dump(out, open(f"../results/rev_{KIND}.json", "w"))
    print("DONE")
