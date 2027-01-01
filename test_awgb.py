"""Quick checks: python test_awgb.py"""

import numpy as np

from awgb import denoise, estimate_sigma, psnr


def scene(n=256):
    y, x = np.mgrid[0:n, 0:n].astype(float)
    image = 60 + 0.3 * x + 20 * np.sin(y / 9)
    image[(x - 128) ** 2 + (y - 128) ** 2 < 60**2] += 70
    return np.clip(image, 0, 255)


def test_noise_estimate():
    noise = np.random.RandomState(0).normal(0, 20, (512, 512))
    assert abs(estimate_sigma(128 + noise) - 20) < 1


def test_gray_and_color():
    clean = scene()
    noisy = clean + np.random.RandomState(1).normal(0, 25, clean.shape)
    gray = denoise(noisy)
    assert gray.shape == clean.shape
    assert psnr(clean, gray) > psnr(clean, noisy) + 8
    assert psnr(clean, denoise(noisy, shifts=2)) > psnr(clean, noisy) + 8
    color = denoise(np.stack([noisy] * 3, 2))
    assert np.allclose(color[..., 1], gray)


def test_odd_size():
    assert denoise(scene()[:101, :77]).shape == (101, 77)


if __name__ == "__main__":
    test_noise_estimate()
    test_gray_and_color()
    test_odd_size()
    print("all tests passed")
