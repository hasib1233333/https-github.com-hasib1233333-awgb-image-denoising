"""PolyU with the second-level noise estimate and with the true noise level."""

import sys
from benchmark import *


def mad2(y):
    return max(
        float(np.median(np.abs(pywt.wavedec2(y, "db4", level=2)[1][2])) / 0.6745), 1e-6
    )


def r(a):
    name, f = a
    x = cv2.imread(f.replace("_real", "_mean"))[..., ::-1].astype(float)
    y = cv2.imread(f)[..., ::-1].astype(float)
    n = nets(True)
    M = gray_methods()
    out = {}
    F = {k: M[k] for k in ("Bilateral", "Guided", "NLM", "TV", "DCT", "SURE-LET")}
    F.update(
        {
            "AWGB": awgb,
            "Wavelet": lambda y, h: bayes(y, h, "sym8", 3),
            "Bilateral-Ib": lambda y, h: bilateral(y, 2.2 * h, 1.5, 7),
        }
    )
    S = {
        "mad2": [mad2(y[..., c]) for c in range(3)],
        "true": [
            float(np.sqrt(np.mean((x[..., c] - y[..., c]) ** 2))) for c in range(3)
        ],
    }
    for t, hs in S.items():
        out[t] = {
            k: score(x, np.stack([fn(y[..., c], hs[c]) for c in range(3)], 2), 2)
            for k, fn in F.items()
        }
        out[t]["FFDNet"] = score(x, cnn.run_ffdnet(n["f"], y, float(np.mean(hs))), 2)
    return [name, S, out]


if __name__ == "__main__":
    J = [
        (os.path.basename(f), f)
        for f in sorted(glob.glob(D + "polyu_dl/*/CroppedImages/*_real.JPG"))
    ]
    with Pool(2) as p:
        R = p.map(r, J, chunksize=2)
    json.dump(R, open("../results/rev_real_sigma.json", "w"))
    for t in ("mad2", "true"):
        print(t, np.mean([q[1][t] for q in R]))
        for k in R[0][2][t]:
            v = np.array([q[2][t][k] for q in R]).mean(0)
            print(f"  {k:14s}{v[0]:.2f} {v[1]:.4f}")
