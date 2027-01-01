"""Run time and peak memory on one CPU core (Linux). Run on an idle machine."""

import sys
import subprocess
import json
import time

M = [
    "Gaussian",
    "Median",
    "Bilateral",
    "Guided",
    "Wavelet",
    "Bilateral-Ib",
    "AWGB-v1",
    "AWGB",
    "AWGB-S",
    "MRBF",
    "GBFMNT",
    "NLM",
    "TV",
    "CycleSpin",
    "DCT",
    "SURE-LET",
    "BLS-GSM",
    "BM3D",
    "DnCNN-B",
    "FFDNet",
]
if len(sys.argv) == 1:
    R = {}
    for m in M:
        R[m] = json.loads(
            subprocess.run(
                ["taskset", "-c", "0", sys.executable, "run_time.py", m],
                capture_output=True,
                text=True,
            )
            .stdout.strip()
            .split("\n")[-1]
        )
        print(f"{m:14s}", R[m], flush=True)
    json.dump(R, open("../results/cost.json", "w"), indent=1)
    sys.exit()
m = sys.argv[1]
from benchmark import *

cfg = json.load(open("../results/mrbf_cfg.json"))
F = gray_methods()
F.update(
    {
        "AWGB": awgb,
        "Wavelet": lambda y, h: bayes(y, h, "sym8", 3),
        "Bilateral-Ib": lambda y, h: bilateral(y, 2.2 * h, 1.5, 7),
        "MRBF": lambda y, h: mrbf(y, h, **cfg["mrbf"]),
        "GBFMNT": lambda y, h: gbfmnt(y, h, **cfg["gbfmnt"]),
    }
)
if m == "BM3D":
    import bm3d

    F["BM3D"] = lambda y, h: bm3d.bm3d(y / 255, sigma_psd=h / 255) * 255
if m == "DnCNN-B":
    n = cnn.dncnn("dncnn_gray_blind.pth", 1, 20)
    F[m] = lambda y, h: cnn.run_dncnn(n, y)
if m == "FFDNet":
    n = cnn.ffdnet("ffdnet_gray.pth", 1, 64, 15)
    F[m] = lambda y, h: cnn.run_ffdnet(n, y, h)
mem = (
    lambda k: int(
        [l for l in open("/proc/self/status") if l.startswith(k)][0].split()[1]
    )
    / 1024
)
run = lambda y: F[m](y, sigma_mad(y))
out = []
rs = np.random.RandomState(0)
im = lambda f: clip(
    cv2.imread(f, 0).astype(float) + rs.normal(0, 25, cv2.imread(f, 0).shape)
)
A = im("../data/BSD68/test12.png")
B = im("../data/Set12/09.png")
run(A[:64, :64])
r0 = mem("VmRSS")
open("/proc/self/clear_refs", "w").write("5")
run(A)
pk = mem("VmHWM") - r0
for y in (A, B):
    run(y)
    t = []
    T0 = time.time()
    while len(t) < 3 or (len(t) < 31 and time.time() - T0 < 6):
        a = time.perf_counter()
        run(y)
        t.append(time.perf_counter() - a)
    out.append(round(1000 * float(np.median(t)), 2))
print(json.dumps({"ms_481x321": out[0], "ms_512x512": out[1], "peak_MB": round(pk, 1)}))
