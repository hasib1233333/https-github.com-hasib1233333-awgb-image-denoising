# AWGB: Adaptive Wavelet–Guided Bilateral Image Denoising

Code and per-image results for the paper

> Md Hasibuzzaman, "Adaptive Wavelet–Guided Bilateral Fusion: A Lightweight, Training-Free Image Denoising Method for Resource-Constrained Visual Sensing Systems" (under review, *Multimedia Tools and Applications*).

AWGB removes noise from grayscale and color images on a CPU. It needs no training data and no manual settings. It takes about 18 ms for a 481×321 grayscale image on one x86 core.

![Data flow of AWGB](figures/Fig1.png)

## Method

1. Estimate the noise level σ̂ from the finest diagonal db4 wavelet subband (MAD rule).
2. Wavelet estimate `I_w`: BayesShrink, sym8, 3 levels.
3. Bilateral estimate `I_b`: diameter 7, σ_s = 1.5, σ_r = 2.2 σ̂, applied to the noisy image.
4. Weight `w = e / (e + 4σ̂)`, where `e` is the 7×7 mean of the Sobel magnitude of `I_w`.
5. Output `w · I_b + (1 − w) · I_w`.

AWGB-S is a slower variant that averages the wavelet estimate over 2×2 shifts.

## Install

```bash
git clone https://github.com/hasib1233333/https-github.com-hasib1233333-awgb-image-denoising.git
cd https-github.com-hasib1233333-awgb-image-denoising
pip install -r requirements.txt
python test_awgb.py
```

## Use

From the command line:

```bash
python awgb.py noisy.png denoised.png
python awgb.py noisy.png denoised.png --shifts 2        # AWGB-S
python awgb.py photo.jpg denoised.png --noise-level 2   # photos already processed by a camera
python awgb.py clean.png denoised.png --add-noise 25    # add noise first and print the PSNR
```

From Python:

```python
import cv2
from awgb import denoise

noisy = cv2.imread("noisy.png", cv2.IMREAD_GRAYSCALE)
result = denoise(noisy)            # float array in [0, 255]
result = denoise(noisy, sigma=25)  # if the noise level is known
```

## Results

Mean PSNR (dB) on 80 grayscale images (Set12 and BSD68) with Gaussian noise, and run time for a 481×321 image on one CPU core:

| Method | σ = 15 | σ = 25 | σ = 50 | Time (ms) |
|---|---|---|---|---|
| Noisy input | 24.77 | 20.45 | 14.90 | – |
| Bilateral (adapted to σ̂) | 29.30 | 26.89 | 23.43 | 8.7 |
| Guided filter | 29.30 | 26.67 | 22.75 | 4.7 |
| Non-local means | 29.43 | 26.97 | 23.72 | 104 |
| Total variation | 29.57 | 27.31 | 24.10 | 85.9 |
| BayesShrink | 29.13 | 26.63 | 23.59 | 9.2 |
| MRBF | 29.65 | 27.26 | 24.20 | 14.9 |
| **AWGB** | 29.91 | 27.28 | 23.98 | 18.0 |
| **AWGB-S** | 30.04 | 27.39 | 24.02 | 39.7 |
| Sliding DCT | 30.52 | 27.87 | 24.24 | 220 |
| SURE-LET | 30.53 | 28.03 | 24.61 | 115 |
| BM3D | 31.13 | 28.59 | 25.22 | 8456 |
| FFDNet | 31.55 | 28.94 | 25.23 | 326 |

Real camera noise (100 PolyU crops): the noisy images have a PSNR of 35.97 dB. AWGB reaches 36.15 dB with the standard noise estimate and 36.96 dB with `--noise-level 2`.

![PSNR against run time](figures/Fig2.png)

## Limits

- Sliding DCT, SURE-LET, BLS-GSM, BM3D, FFDNet and DnCNN are more accurate than AWGB. Use AWGB when they are too slow.
- SSIM is lower than that of NLM and TV at low noise, because some residual noise stays in flat areas.
- The noise model is white Gaussian noise. On processed camera photos the standard noise estimate is far too low; use `--noise-level 2`. TV and the guided filter are better than AWGB there.
- Times were measured on an x86 server core, not on an embedded board.

## Repository layout

| Path | Content |
|---|---|
| `awgb.py` | The method: Python functions and command line |
| `test_awgb.py` | Short tests |
| `experiments/` | Scripts for all experiments, tables and figures in the paper |
| `results/` | Results for every image, noise level and trial |
| `tables/`, `figures/` | Tables and figures generated from `results/` |
| `data/`, `weights/` | Empty; see below |

## Reproduce the paper

The tables can be built from the stored results without any dataset:

```bash
pip install -r experiments/requirements.txt
cd experiments
python make_tables.py
python analyze.py
```

To run the experiments again, download the data first.

| Folder | Source |
|---|---|
| `data/Set12`, `data/BSD68`, `data/Kodak24`, `data/McMaster` | `testsets` folder of [cszn/FFDNet](https://github.com/cszn/FFDNet) |
| `data/Train400` | Training images of [cszn/DnCNN](https://github.com/cszn/DnCNN) |
| `data/polyu_dl/<any name>/CroppedImages` | [csjunxu/PolyU-Real-World-Noisy-Images-Dataset](https://github.com/csjunxu/PolyU-Real-World-Noisy-Images-Dataset) |
| `weights/*.pth` | `dncnn_gray_blind`, `dncnn_color_blind`, `ffdnet_gray`, `ffdnet_color` from release v1.0 of [cszn/KAIR](https://github.com/cszn/KAIR) |

File names must match those in `results/` (for example `Set12/01.png`, `McMaster/1.tif`). Run all commands inside `experiments/`:

| Command | Purpose |
|---|---|
| `python convert_weights.py` | Convert the network weights to `.npz` |
| `python tune_filters.py`, `tune_fusion.py`, `tune_sensitivity.py`, `tune_hybrids.py` | Choose the constants on 100 Train400 images |
| `python benchmark.py gray`, `color` or `real` | Main tests |
| `python benchmark_hybrids.py` | MRBF and GBFMNT; BM3D on PolyU |
| `python benchmark_bm3d.py gray` or `color` | BM3D on images with Gaussian noise |
| `python benchmark_real_sigma.py` | PolyU with other noise estimates |
| `python ssim_regions.py` | SSIM in flat and textured areas |
| `python run_time.py` | Run time and memory (Linux only) |
| `python make_figure1.py`, `make_figures.py` | Figures |

The noise is generated with the seed `10000·σ + trial`, so the results can be repeated exactly with the same library versions. Each script overwrites its file in `results/`. The exception is `benchmark_bm3d.py`, which writes `bm3d_gray.json` and `bm3d_color.json`; the tables use the stored BM3D values in `bm3d_gray_paper.json` and `bm3d_color_paper.json`.

## Citation

See `CITATION.cff`. Please cite the paper if you use this code.

## License

MIT (see `LICENSE`). The datasets, the network weights and the `bm3d` package have their own licenses and are not included.

## Contact

Md Hasibuzzaman, Department of Electrical Engineering, National Taipei University, Taiwan. Email: hsbuzzaman@gmail.com
