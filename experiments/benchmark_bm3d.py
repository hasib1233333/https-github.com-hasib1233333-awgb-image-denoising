"""BM3D on the synthetic-noise images, with the same noise as benchmark.py.

Usage: python benchmark_bm3d.py gray|color   (slow: about 8 s per image)
"""

import glob
import json
import os
import sys
from multiprocessing import Pool

import bm3d
import cv2
import numpy as np

from benchmark import score
from methods import sigma_mad

DATA = "../data/"
SIGMAS = (15, 25, 50)
TRIALS = 3


def filter_channel(y, h):
    return bm3d.bm3d(y / 255, sigma_psd=h / 255) * 255


def run(job):
    name, path, color = job
    out = {}
    if color:
        x = cv2.imread(path)[..., ::-1].astype(float)
    else:
        x = cv2.imread(path, 0).astype(float)
    for sigma in SIGMAS:
        scores = []
        for trial in range(1 if color else TRIALS):
            rng = np.random.RandomState(10000 * sigma + trial)
            y = np.clip(x + rng.normal(0, sigma, x.shape), 0, 255)
            if color:
                # the three channels share the mean of their noise estimates
                h = np.mean([sigma_mad(y[..., c]) for c in range(3)])
                z = np.stack([filter_channel(y[..., c], h) for c in range(3)], 2)
                scores.append(score(x, z, 2))
            else:
                scores.append(score(x, filter_channel(y, sigma_mad(y))))
        p, s = np.mean(scores, 0)
        out[str(sigma)] = {"BM3D": {"psnr_mean": p, "ssim_mean": s}}
    return name, out


if __name__ == "__main__":
    color = sys.argv[1] == "color"
    sets = ("Kodak24", "McMaster") if color else ("Set12", "BSD68")
    jobs = [
        (d + "_" + os.path.splitext(os.path.basename(f))[0], f, color)
        for d in sets
        for f in sorted(glob.glob(DATA + d + "/*"))
    ]
    with Pool(2) as pool:
        result = dict(pool.map(run, jobs, chunksize=1))
    name = "bm3d_color.json" if color else "bm3d_gray.json"
    with open("../results/" + name, "w") as f:
        json.dump(result, f, indent=1)
