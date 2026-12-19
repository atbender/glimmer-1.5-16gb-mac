"""Read EXL3 safetensors on demand and build the 52-layer target."""

import fcntl
import struct
import json
from functools import lru_cache
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
from mlx_lm.models.muse_glimmer import ModelArgs, DecoderLayer
from transformers import AutoTokenizer
import numpy as np
from trellis import project


@lru_cache(None)
def header(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        return 8 + n, json.loads(f.read(n))


ROOT = Path(__file__).resolve().parent
index = json.loads((ROOT / "index.json").read_text())["weight_map"]


def arr(k, file=None):
    path = ROOT / (file or index[k])
    off, d = header(path)
    v = d[k]
    dtype = dict(F16="f2", BF16="u2", I32="i4", I16="u2", F32="f4")[v["dtype"]]
    return np.memmap(
        path,
        mode="r",
        dtype=dtype,
        offset=off + v["data_offsets"][0],
        shape=tuple(v["shape"]),
    )


def fp(x):
    y = mx.array(np.array(x))
    if y.dtype == mx.uint16:
        y = y.view(mx.bfloat16).astype(mx.float16)
    mx.eval(y)
    return y


class PackedLinear:
    """Target-only inference path. Keep each contiguous bank below 164 MB."""

    def __init__(self, prefix, file=None):
        def load(k):
            return arr(prefix + "." + k, file)

        self.su = fp(load("suh"))
        self.sv = fp(load("svh"))
        self.k, self.n = self.su.size, self.sv.size
        raw = load("trellis")
        self.bits = raw.shape[-1] // 16
        assert raw.shape == (self.k // 16, self.n // 16, 16 * self.bits)
        self.mcg = file is not None
        assert (int(load("mcg" if self.mcg else "mul1")) & 0xFFFFFFFF) == (
            0xCBAC1FED if self.mcg else 0x83DCD12D
        )
        # Write K-major slices in output-column order without an extra copy of the whole head.
        self.ws = []
        for n in range(0, self.n, 32768):
            a = raw[:, n // 16 : (n + 32768) // 16].view(np.uint32)
            v = mx.array(
                np.ascontiguousarray(np.array(a, order="C").transpose(1, 0, 2))
            )
            mx.eval(v)
            self.ws.append(v)

    __call__ = project


base = "model.language_model."
cfg = ModelArgs.from_dict(json.load(open("config.json")))


def layer(i, mixed=False):
    m = DecoderLayer(cfg, i)
    root = base + f"layers.{i}."
    for k in [
        "input_layernorm",
        "post_attention_layernorm",
        "pre_feedforward_layernorm",
        "post_feedforward_layernorm",
    ]:
        getattr(m, k).weight = fp(arr(root + k + ".weight"))
    for module, names in [
        ("self_attn", ["q", "k", "v", "o", "gate"]),
        ("mlp", ["up", "down", "gate"]),
    ]:
        for k in names:
            name = k + "_proj"
            if mixed and module == "mlp" and k in ("up", "gate"):
                l = PackedLinear(k, f"e{i:02}.safetensors")
            else:
                l = PackedLinear(root + module + "." + name)
            setattr(getattr(m, module), name, l)
    return m


def table():
    return arr(base + "embed_tokens.weight")


def embed(tbl, ids, raw=False):
    h = fp(tbl[np.asarray(ids)]).reshape(1, -1, 6656)
    return h if raw else mx.fast.rms_norm(h, None, cfg.rms_norm_eps)


def last():
    m = nn.RMSNorm(cfg.hidden_size, eps=cfg.rms_norm_eps)
    m.weight = fp(arr(base + "norm.weight"))
    return m


def lock_mini():
    global lock
    lock = open(".race.lock", "a")
    fcntl.flock(lock, fcntl.LOCK_EX)
    mx.set_wired_limit(
        min(11_300_000_000, mx.device_info()["max_recommended_working_set_size"])
    )
    mx.set_cache_limit(16_000_000)


class Target:
    def __init__(self):
        self.tok = AutoTokenizer.from_pretrained(".", local_files_only=True)
        keep = set(json.loads((ROOT / "keep.json").read_text()))
        self.table = table()
        self.blocks = [layer(i, i not in keep) for i in range(52)]
        self.last = last()
        self.projection = PackedLinear("lm_head")

    def head(self, h):
        return self.projection(h)[..., : cfg.vocab_size]

    def verify(self, ids, cache, prompt=False):
        if len(ids) > 32:
            # Only the last prefill token needs vocabulary scores.
            feats = []
            for j in range(0, len(ids), 32):
                pred, h = self.chunk(ids[j : j + 32], cache, prompt, j + 32 >= len(ids))
                feats.append(h)
            return pred, mx.concatenate(feats, axis=1)
        return self.chunk(ids, cache, prompt, True)
