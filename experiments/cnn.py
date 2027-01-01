"""DnCNN-B and FFDNet with the weights released by their authors."""

import torch
import torch.nn as nn
import numpy as np
import os

torch.set_num_threads(1)
W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "weights")


def _load(net, f):
    z = np.load(os.path.join(W, f.replace(".pth", ".npz")))
    ks = sorted(z.files)
    assert len(ks) == len(net.state_dict()), (f, len(ks), len(net.state_dict()))
    net.load_state_dict(
        dict(zip(net.state_dict(), [torch.from_numpy(z[k]) for k in ks]))
    )
    return net.eval()


def dncnn(f, nc, depth):
    L = [nn.Conv2d(nc, 64, 3, 1, 1), nn.ReLU()]
    for _ in range(depth - 2):
        L += [nn.Conv2d(64, 64, 3, 1, 1), nn.ReLU()]
    return _load(nn.Sequential(*L, nn.Conv2d(64, nc, 3, 1, 1)), f)


def ffdnet(f, nc, nf, depth):
    L = [nn.Conv2d(4 * nc + 1, nf, 3, 1, 1), nn.ReLU()]
    for _ in range(depth - 2):
        L += [nn.Conv2d(nf, nf, 3, 1, 1), nn.ReLU()]
    return _load(nn.Sequential(*L, nn.Conv2d(nf, 4 * nc, 3, 1, 1)), f)


def _t(y):
    y = y if y.ndim == 3 else y[..., None]
    return torch.from_numpy((y / 255.0).transpose(2, 0, 1)[None].astype(np.float32))


def _n(t):
    a = t[0].numpy().transpose(1, 2, 0).astype(np.float64) * 255
    return a[..., 0] if a.shape[2] == 1 else a


@torch.no_grad()
def run_dncnn(net, y):
    x = _t(y)
    return _n(x - net(x))


@torch.no_grad()
def run_ffdnet(net, y, s):
    x = _t(y)
    h, w = x.shape[-2:]
    x = nn.functional.pad(x, (0, w % 2, 0, h % 2), mode="replicate")
    u = nn.functional.pixel_unshuffle(x, 2)
    m = torch.full_like(u[:, :1], s / 255.0)
    return _n(nn.functional.pixel_shuffle(net(torch.cat([u, m], 1)), 2)[..., :h, :w])
