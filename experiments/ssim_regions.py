"""SSIM and RMSE in the flattest and most textured quarter of each image (sigma = 15)."""

import sys
from benchmark import *

M = gray_methods()
F = {
    "AWGB": awgb,
    "Wavelet": lambda y, h: bayes(y, h, "sym8", 3),
    "Bilateral-Ib": lambda y, h: bilateral(y, 2.2 * h, 1.5, 7),
    "NLM": M["NLM"],
    "TV": M["TV"],
}
R = {k: [] for k in F}
for f in sorted(glob.glob(D + "Set12/*")) + sorted(glob.glob(D + "BSD68/*")):
    x = cv2.imread(f, 0).astype(float)
    y = clip(x + np.random.RandomState(150000).normal(0, 15, x.shape))
    h = sigma_mad(y)
    v = uniform_filter(x * x, 7) - uniform_filter(x, 7) ** 2
    q = np.percentile(v, [25, 75])
    for k, fn in F.items():
        o = clip(fn(y, h))
        m = ssim(x, o, data_range=255, full=True)[1]
        e = (o - x) ** 2
        R[k].append(
            [
                m[v <= q[0]].mean(),
                m[v >= q[1]].mean(),
                np.sqrt(e[v <= q[0]].mean()),
                np.sqrt(e[v >= q[1]].mean()),
            ]
        )
json.dump(
    {k: np.mean(v, 0).tolist() for k, v in R.items()},
    open("../results/ssim_regions.json", "w"),
)
for k, v in R.items():
    print(k, "SSIM flat/textured, RMSE flat/textured", np.mean(v, 0).round(3))
