"""Convert legacy .pth to .npz without executing arbitrary pickle code (whitelist only)."""

import pickle
import io
import sys
import glob
import collections
import numpy as np
import struct


class S:
    pass


DT = {"FloatStorage": ("<f4", 4), "LongStorage": ("<i8", 8)}


def rebuild(st, off, size, stride, *a):
    return (st, off, tuple(size), tuple(stride))


class U(pickle.Unpickler):
    def find_class(self, m, n):
        if (m, n) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        if (m, n) == ("torch._utils", "_rebuild_tensor_v2"):
            return rebuild
        if m == "torch" and n in DT:
            return n
        raise pickle.UnpicklingError(f"blocked {m}.{n}")

    def persistent_load(self, p):
        assert p[0] == "storage" and p[1] in DT
        return (p[1], str(p[2]), p[4])


for f in sorted(glob.glob("../weights/*.pth")):
    fh = open(f, "rb")
    for _ in range(3):
        U(fh).load()
    sd = U(fh).load()
    keys = U(fh).load()
    types = {v[0][1]: v[0][0] for v in sd.values()}
    st = {}
    for k in keys:
        n = struct.unpack("<q", fh.read(8))[0]
        d, b = DT[types[str(k)]]
        st[str(k)] = np.frombuffer(fh.read(n * b), d)
    out = {}
    for i, (k, (s, off, size, stride)) in enumerate(sd.items()):
        out[f"{i:03d}|{k}"] = np.lib.stride_tricks.as_strided(
            st[s[1]][off:], size, [q * DT[s[0]][1] for q in stride]
        ).copy()
    np.savez(f[:-4] + ".npz", **out)
    w = [v for v in out.values() if v.ndim == 4]
    print(
        f,
        len(w),
        w[0].shape,
        w[-1].shape,
        sum(v.size for v in out.values()),
        [k for k in list(out)[:4]],
    )
