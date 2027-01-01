"""Denoisers used in the revised AWGB study. float64 grayscale in [0,255]."""

import os

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np
import pywt
import cv2
from scipy.fft import dctn, idctn
from scipy.ndimage import uniform_filter

cv2.setNumThreads(1)
clip = lambda x: np.clip(x, 0, 255)


def sigma_mad(y, wl="db4"):
    return max(float(np.median(np.abs(pywt.dwt2(y, wl)[1][2])) / 0.6745), 1e-6)


# ---- wavelet branch
def bayes(y, s, wl="db4", L=3):
    c = pywt.wavedec2(y, wl, level=L)
    out = [c[0]]
    for lev in c[1:]:
        t = []
        for b in lev:
            sx = np.sqrt(max(np.mean(b * b) - s * s, 0.0))
            T = np.abs(b).max() if sx < 1e-4 else s * s / sx
            t.append(pywt.threshold(b, T, "soft"))
        out.append(tuple(t))
    return pywt.waverec2(out, wl)[: y.shape[0], : y.shape[1]]


def cyclespin(y, s, wl="db4", L=3, n=4):
    a = np.zeros_like(y)
    for i in range(n):
        for j in range(n):
            a += np.roll(bayes(np.roll(y, (i, j), (0, 1)), s, wl, L), (-i, -j), (0, 1))
    return a / (n * n)


# ---- spatial filters
def bilateral(y, sc, ss, d=9):
    return cv2.bilateralFilter(y.astype(np.float32), d, float(sc), float(ss)).astype(
        np.float64
    )


def joint_bilateral(y, g, sc, ss, d=9):
    r = d // 2
    yp = np.pad(y, r, "reflect")
    gp = np.pad(g, r, "reflect")
    H, W = y.shape
    num = np.zeros_like(y)
    den = np.zeros_like(y)
    for i in range(-r, r + 1):
        for j in range(-r, r + 1):
            if i * i + j * j > r * r:
                continue
            gg = gp[r + i : r + i + H, r + j : r + j + W]
            yy = yp[r + i : r + i + H, r + j : r + j + W]
            w = np.exp(-(i * i + j * j) / (2 * ss * ss) - (gg - g) ** 2 / (2 * sc * sc))
            num += w * yy
            den += w
    return num / den


def guided(y, eps, r=2, g=None):
    g = y if g is None else g
    b = lambda x: cv2.blur(x, (2 * r + 1, 2 * r + 1))
    mg, my = b(g), b(y)
    a = (b(g * y) - mg * my) / (b(g * g) - mg * mg + eps)
    c = my - a * mg
    return b(a) * g + b(c)


def nlm(y, h):
    return cv2.fastNlMeansDenoising(
        np.rint(clip(y)).astype(np.uint8), None, float(h), 7, 21
    ).astype(np.float64)


def tv(y, weight):
    from skimage.restoration import denoise_tv_chambolle

    return denoise_tv_chambolle(y, weight=weight, max_num_iter=100)


def gaussian(y):
    return cv2.GaussianBlur(y, (5, 5), 1.2)


def median(y):
    return cv2.medianBlur(y.astype(np.float32), 5).astype(np.float64)


# ---- sliding-window DCT, hard threshold (Yu & Sapiro)
def dct_denoise(y, s, k=3.0, B=8):
    H, W = y.shape
    P = B - 1
    yp = np.pad(y, ((P, P + B), (P, P + B)), "reflect")
    acc = np.zeros_like(yp)
    cnt = np.zeros_like(yp)
    for i in range(B):
        for j in range(B):
            h = (yp.shape[0] - i) // B
            w = (yp.shape[1] - j) // B
            q = (
                yp[i : i + h * B, j : j + w * B]
                .reshape(h, B, w, B)
                .transpose(0, 2, 1, 3)
            )
            c = dctn(q, axes=(2, 3), norm="ortho")
            m = np.abs(c) > k * s
            m[:, :, 0, 0] = True
            q = (
                idctn(c * m, axes=(2, 3), norm="ortho")
                .transpose(0, 2, 1, 3)
                .reshape(h * B, w * B)
            )
            acc[i : i + h * B, j : j + w * B] += q
            cnt[i : i + h * B, j : j + w * B] += 1
    return (acc / cnt)[P : P + H, P : P + W]


# ---- undecimated Haar SURE-LET (Blu & Luisier 2007)
def surelet(y, s, L=4):
    pad = 2**L
    z = np.pad(y, pad, "reflect")
    N = z.size
    F = []
    D = []
    low = z

    def f(x, o, ax, sg):
        return 0.5 * (x + sg * np.roll(x, o, ax))

    def a_(x, o, ax, sg):
        return 0.5 * (x + sg * np.roll(x, -o, ax))

    def syn(x, lev, sa, sb):
        o = 2**lev
        x = a_(a_(x, o, 0, sa), o, 1, sb)
        for l in range(lev - 1, -1, -1):
            x = a_(a_(x, 2**l, 0, 1), 2**l, 1, 1)
        return x

    for lev in range(L):
        o = 2**lev
        g = [f(low, o, 0, -1), f(low, o, 0, 1)]
        for sa, sb in ((-1, 1), (1, -1), (-1, -1)):
            w = f(g[0] if sa < 0 else g[1], o, 1, sb)
            nv = 4.0 ** -(lev + 1)
            sb_ = s * np.sqrt(nv)
            al = nv  # ||analysis filter||^2
            e = (w / (3 * sb_)) ** 8
            ex = np.exp(-np.minimum(e, 700))
            F.append(syn(w, lev, sa, sb))
            D.append(al * w.size)
            F.append(syn((1 - ex) * w, lev, sa, sb))
            D.append(al * np.sum(1 - ex + 8 * e * ex))
        low = f(g[1], o, 1, 1)
    base = syn(low, L - 1, 1, 1)
    A = np.stack([q.ravel() for q in F])
    r = (z - base).ravel()
    # minimize SURE: |base+sum a F - x|^2 ; <F,x> estimated by <F,y>-s^2 div
    M = A @ A.T
    c = A @ r - s * s * np.array(D)
    a = np.linalg.lstsq(M, c, rcond=1e-10)[0]
    out = base + (a @ A).reshape(z.shape)
    return out[pad:-pad, pad:-pad]


# ---- BLS-GSM (Portilla et al. 2003), steerable pyramid, 3x3 + parent
def _gsm_band(Y, Cw):
    n, M = Y.shape
    Cy = Y @ Y.T / M
    S = np.linalg.cholesky(Cw + 1e-9 * np.trace(Cw) / n * np.eye(n))
    Cu = Cy - Cw
    l, V = np.linalg.eigh((Cu + Cu.T) / 2)
    l = np.maximum(l, 0)
    Cu = (V * l) @ V.T
    iS = np.linalg.inv(S)
    lam, Q = np.linalg.eigh(iS @ Cu @ iS.T)
    lam = np.maximum(lam, 0)
    v2 = (Q.T @ iS @ Y) ** 2
    m = (S @ Q)[0]
    v = Q.T @ iS @ Y
    lz = np.arange(-20.5, 3.5 + 1e-9, 0.5 * 2)
    num = 0
    den = 0
    logs = []
    est = []
    for z in np.exp(lz):
        d = z * lam + 1
        logs.append(-0.5 * (np.sum(np.log(d)) + (v2 / d[:, None]).sum(0)))
        est.append((m * (z * lam / d)) @ v)
    logs = np.array(logs)
    logs -= logs.max(0)
    p = np.exp(logs)
    return (p * np.array(est)).sum(0) / p.sum(0)


_NC = {}


def _pyr(x, h):
    import pyrtools as pt

    return pt.pyramids.SteerablePyramidFreq(x, height=h, order=3, is_complex=False)


def _neigh(b, par=None):
    R = [b] + [
        np.roll(b, (i, j), (0, 1))
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        if (i, j) != (0, 0)
    ]
    if par is not None:
        R.append(
            cv2.resize(par, (b.shape[1], b.shape[0]), interpolation=cv2.INTER_LINEAR)
        )
    return np.stack([r.ravel() for r in R])


def blsgsm(y, s, h=4):
    H, W = y.shape
    m = 2 ** (h + 1)
    Hp = int(np.ceil((H + 32) / m) * m)
    Wp = int(np.ceil((W + 32) / m) * m)
    t, l = (Hp - H) // 2, (Wp - W) // 2
    z = np.pad(y, ((t, Hp - H - t), (l, Wp - W - l)), "reflect")
    mu = z.mean()
    P = _pyr(z - mu, h)
    if (Hp, Wp) not in _NC:
        n = _pyr(np.random.RandomState(0).randn(Hp, Wp), h)
        _NC[(Hp, Wp)] = {}
        for k, b in n.pyr_coeffs.items():
            if k == "residual_lowpass":
                continue
            par = (
                n.pyr_coeffs.get((k[0] + 1, k[1])) if k != "residual_highpass" else None
            )
            q = _neigh(b, par)
            _NC[(Hp, Wp)][k] = q @ q.T / q.shape[1]
    new = {}
    for k, b in P.pyr_coeffs.items():
        if k == "residual_lowpass":
            continue
        par = P.pyr_coeffs.get((k[0] + 1, k[1])) if k != "residual_highpass" else None
        new[k] = _gsm_band(_neigh(b, par), s * s * _NC[(Hp, Wp)][k]).reshape(b.shape)
    for k in new:
        P.pyr_coeffs[k] = new[k]
    return (P.recon_pyr() + mu)[t : t + H, l : l + W]


# ---- fusion
def edge_density(g, win=7):
    gx = cv2.Sobel(g, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(g, cv2.CV_64F, 0, 1, ksize=3)
    return uniform_filter(np.hypot(gx, gy), win)


def norm_pct(e, lo=5, hi=95):
    a, b = np.percentile(e, [lo, hi])
    return np.clip((e - a) / max(b - a, 1e-6), 0, 1)


# ---- earlier wavelet/bilateral hybrids
def mrbf(y, s, k=1.5, ss=1.8, L=2, wl="db8", rk=0.5):
    """Multiresolution bilateral filter (Zhang & Gunturk 2008): bilateral on approximations, BayesShrink on details."""

    def rec(a, l):
        if l == 0:
            return bilateral(a, k * s, ss, 9)
        A, det = pywt.dwt2(a, wl)
        A = rec(A / 2, l - 1) * 2
        o = []
        for b in det:
            sx = np.sqrt(max(np.mean(b * b) - s * s, 0.0))
            o.append(
                pywt.threshold(b, np.abs(b).max() if sx < 1e-4 else s * s / sx, "soft")
            )
        r = pywt.idwt2((A, tuple(o)), wl)[: a.shape[0], : a.shape[1]]
        return bilateral(r, k * s * rk, ss, 9)

    return rec(y, L)


def gbfmnt(y, s, k=5.0, ss=1.8, L=3, wl="db8"):
    """Bilateral filter plus method-noise thresholding (Shreyamsha Kumar 2013)."""
    b = bilateral(y, k * s, ss, 11)
    return b + bayes(y - b, s, wl, L)
