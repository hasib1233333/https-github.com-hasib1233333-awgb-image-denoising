"""Adaptive Wavelet-Guided Bilateral (AWGB) image denoising.

The filter averages a BayesShrink wavelet estimate and a bilateral estimate
of the same noisy image. The weight compares local edge density with the
noise level. No training data and no manual settings are needed.

Images are float arrays in the range [0, 255], grayscale (H, W) or color
(H, W, 3). Color images are filtered channel by channel.

Command line:
    python awgb.py noisy.png denoised.png
    python awgb.py noisy.png denoised.png --shifts 2        (AWGB-S)
    python awgb.py photo.jpg denoised.png --noise-level 2   (processed photos)
    python awgb.py clean.png denoised.png --add-noise 25    (test with PSNR)
"""

import argparse

import cv2
import numpy as np
import pywt
from scipy.ndimage import uniform_filter


def estimate_sigma(y, level=1):
    """Noise standard deviation from the diagonal db4 subband (MAD rule).

    level=1 is the standard choice for white noise. level=2 suits images that
    a camera has already processed, where the finest subband is nearly empty.
    """
    diagonal = pywt.wavedec2(y, "db4", level=level)[1][2]
    return max(float(np.median(np.abs(diagonal))) / 0.6745, 1e-6)


def wavelet_branch(y, sigma, wavelet="sym8", levels=3):
    """BayesShrink: one soft threshold per detail subband."""
    coeffs = pywt.wavedec2(y, wavelet, level=levels)
    out = [coeffs[0]]
    for bands in coeffs[1:]:
        shrunk = []
        for b in bands:
            signal = np.sqrt(max(np.mean(b * b) - sigma**2, 0.0))
            t = np.abs(b).max() if signal < 1e-4 else sigma**2 / signal
            shrunk.append(pywt.threshold(b, t, "soft"))
        out.append(tuple(shrunk))
    return pywt.waverec2(out, wavelet)[: y.shape[0], : y.shape[1]]


def bilateral_branch(y, sigma, k=2.2, sigma_s=1.5, diameter=7):
    """Bilateral filter whose range width follows the noise level."""
    out = cv2.bilateralFilter(y.astype(np.float32), diameter, k * sigma, sigma_s)
    return out.astype(np.float64)


def fusion_weight(wavelet_estimate, sigma, c=4.0, window=7):
    """w = e / (e + c * sigma), with e the mean Sobel magnitude in a window."""
    gx = cv2.Sobel(wavelet_estimate, cv2.CV_64F, 1, 0, ksize=3)
    gy = cv2.Sobel(wavelet_estimate, cv2.CV_64F, 0, 1, ksize=3)
    e = uniform_filter(np.hypot(gx, gy), window)
    return e / (e + c * sigma + 1e-9)


def _denoise_channel(y, sigma, shifts):
    if shifts == 1:
        i_w = wavelet_branch(y, sigma)
        c = 4.0
    else:
        i_w = np.zeros_like(y)
        for i in range(shifts):
            for j in range(shifts):
                moved = wavelet_branch(np.roll(y, (i, j), (0, 1)), sigma)
                i_w += np.roll(moved, (-i, -j), (0, 1))
        i_w /= shifts**2
        c = 8.0
    i_b = bilateral_branch(y, sigma)
    w = fusion_weight(i_w, sigma, c)
    return w * i_b + (1 - w) * i_w


def denoise(image, sigma=None, shifts=1, noise_level=1):
    """Denoise an image.

    sigma        noise standard deviation; estimated per channel if None
    shifts       1 for AWGB; 2 for AWGB-S (wavelet branch over 2 x 2 shifts)
    noise_level  wavelet level of the noise estimate, 1 or 2
    """
    image = np.asarray(image, dtype=np.float64)
    if image.ndim == 2:
        s = estimate_sigma(image, noise_level) if sigma is None else sigma
        return np.clip(_denoise_channel(image, s, shifts), 0, 255)
    channels = [
        denoise(image[..., k], sigma, shifts, noise_level)
        for k in range(image.shape[2])
    ]
    return np.stack(channels, axis=2)


def psnr(reference, image):
    mse = np.mean((np.asarray(reference, float) - image) ** 2)
    return 10 * np.log10(255**2 / mse)


def main():
    p = argparse.ArgumentParser(description="AWGB image denoising")
    p.add_argument("input")
    p.add_argument("output")
    p.add_argument("--sigma", type=float, help="noise level, if known")
    p.add_argument("--shifts", type=int, default=1, choices=(1, 2))
    p.add_argument("--noise-level", type=int, default=1, choices=(1, 2))
    p.add_argument(
        "--add-noise",
        type=float,
        metavar="S",
        help="treat the input as clean and add Gaussian noise first",
    )
    a = p.parse_args()

    image = cv2.imread(a.input, cv2.IMREAD_UNCHANGED)
    if image is None:
        p.error(f"cannot read {a.input}")
    if image.dtype != np.uint8:
        p.error("only 8-bit images are supported")
    if image.ndim == 3:
        image = image[..., :3]  # drop an alpha channel
    clean = image.astype(np.float64)
    noisy = clean
    if a.add_noise:
        noise = np.random.RandomState(0).normal(0, a.add_noise, clean.shape)
        noisy = np.clip(clean + noise, 0, 255)

    result = denoise(noisy, a.sigma, a.shifts, a.noise_level)
    if not cv2.imwrite(a.output, np.rint(result).astype(np.uint8)):
        p.error(f"cannot write {a.output}")
    if a.add_noise:
        print(
            f"PSNR noisy {psnr(clean, noisy):.2f} dB, "
            f"denoised {psnr(clean, result):.2f} dB"
        )


if __name__ == "__main__":
    main()
