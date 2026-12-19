import ctypes as ct
import json
import time
from pathlib import Path

import mlx.core as mx
import numpy as np

layout = json.load(open("layout.json"))
pack = ct.CDLL("./pack.dylib").pack
pack.argtypes = [ct.c_void_p] * 4 + [ct.c_int] * 3


def read(name):
    off, typ, *shape = layout[name + ".weight"]
    if typ == "Q4_K":
        shape[-1] = shape[-1] // 256 * 144
    else:
        assert typ == "F32"
    return np.memmap(
        "glimmer.gguf",
        dtype="u1" if typ == "Q4_K" else "<f4",
        mode="r",
        shape=tuple(shape),
        offset=off,
    )


def quant(x, b, g):
    rows = x.shape[0]
    cols = x.shape[1] // 144 * 256
    if (
        b not in (3, 4)
        or g not in (64, 128)
        or x.dtype != np.uint8
        or x.ndim != 2
        or x.shape[1] % 144
        or not x.flags.c_contiguous
    ):
        raise ValueError("expected contiguous Q4_K blocks")
    w = np.empty((rows, cols * b // 32), np.uint32)
    s = np.empty((rows, cols // g), np.float16)
    a = np.empty_like(s)
    if pack(*(z.ctypes.data for z in (x, w, s, a)), rows * cols // 256, b, g):
        raise ValueError("nonuniform Q4_K block")
    return dict(weight=mx.array(w), scales=mx.array(s), biases=mx.array(a))


def spec(key):
    if key in ("ffn_gate", "ffn_up"):
        return 3, 128
    if key == "ffn_down":
        return 3, 64
    return 4, 128


def convert():
    root = Path("mixed")
    root.mkdir(exist_ok=True)
    for i in ["head"] + list(range(52)):
        out = root / f"{i}.safetensors"
        if out.exists():
            continue
        start = time.monotonic()
        weights = {}
        if i == "head":
            names = ["output", "output_norm"]
        else:
            names = [n[:-7] for n in layout if n.startswith(f"blk.{i}.")]
        for name in names:
            x = read(name)
            key = name.split(".")[-1]
            if key in ("attn_q_norm", "attn_k_norm"):
                assert np.allclose(
                    x, 3.87 if key == "attn_q_norm" else 1.0, rtol=0.001
                ), x[:2]
            elif x.ndim == 1:
                weights[key] = mx.array(x.astype(np.float16))
            else:
                for suf, value in quant(x, *spec(key)).items():
                    weights[key + "." + suf] = value
            del x
        tmp = root / "convert.safetensors"
        mx.save_safetensors(str(tmp), weights)
        tmp.replace(out)
        del weights
        mx.clear_cache()
        print(i, round(time.monotonic() - start, 2), out.stat().st_size, flush=True)


if __name__ == "__main__":
    convert()
