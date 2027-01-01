"""MRBF and GBFMNT on the grayscale images, and BM3D on PolyU."""

import sys
from benchmark import *
import bm3d

MR = json.load(open("../results/mrbf_cfg.json"))


def g(a):
    name, f, s, t = a
    x = cv2.imread(f, 0).astype(float)
    y = np.clip(x + np.random.RandomState(10000 * s + t).normal(0, s, x.shape), 0, 255)
    h = sigma_mad(y)
    return [
        name,
        s,
        t,
        {
            "MRBF": score(x, mrbf(y, h, **MR["mrbf"])),
            "GBFMNT": score(x, gbfmnt(y, h, **MR["gbfmnt"])),
        },
        {},
    ]


def r(a):
    name, f, s, t = a
    x = cv2.imread(f.replace("_real", "_mean"))[..., ::-1].astype(float)
    y = cv2.imread(f)[..., ::-1].astype(float)
    return [
        name,
        0,
        0,
        {
            "BM3D": score(
                x,
                np.stack(
                    [
                        bm3d.bm3d(y[..., c] / 255, sigma_psd=sigma_mad(y[..., c]) / 255)
                        * 255
                        for c in range(3)
                    ],
                    2,
                ),
                2,
            )
        },
        {},
    ]


if __name__ == "__main__":
    with Pool(2) as p:
        J = [
            (d + "/" + os.path.basename(f), f, s, t)
            for d in ("Set12", "BSD68")
            for f in sorted(glob.glob(D + d + "/*.png"))
            for s in (15, 25, 50)
            for t in range(3)
        ]
        json.dump(p.map(g, J, chunksize=4), open("../results/rev_hybrids.json", "w"))
        print("hyb done", flush=True)
        J = [
            ("PolyU/" + os.path.basename(f), f, 0, 0)
            for f in sorted(glob.glob(D + "polyu_dl/*/CroppedImages/*_real.JPG"))
        ]
        json.dump(p.map(r, J, chunksize=2), open("../results/rev_bm3d_real.json", "w"))
        print("bm3d real done", flush=True)
