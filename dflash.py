"""Glimmer 1.5 DFlash2 draft pass for this M1 text experiment."""

import json
import struct

import mlx.core as mx
import mlx.nn as nn
import numpy as np


def load_draft(path):
    # Keep selector rows as file-backed BF16. Read only the candidates we visit.
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        layout = json.loads(f.read(size))
    data = {}
    books = {}
    for name, t in layout.items():
        if name == "__metadata__":
            continue
        buf = np.memmap(
            path,
            mode="r",
            offset=8 + size + t["data_offsets"][0],
            dtype={"BF16": "<u2", "U32": "<u4"}[t["dtype"]],
            shape=tuple(t["shape"]),
        )
        if "codebook" in name:
            books[name.split(".")[1]] = buf
            continue
        a = mx.array(buf)
        if t["dtype"] == "BF16":
            a = a.view(mx.bfloat16).astype(mx.float16)
        if "kernel_projection.weight" in name:
            q = mx.quantize(a, group_size=64, bits=4)
            mx.eval(*q)
            for k, x in zip(("weight", "scales", "biases"), q):
                data[name[:-6] + k] = x
        else:
            mx.eval(a)
            data[name] = a
    return data, books


def rows(book, ids):
    return (book[ids].astype(np.uint32) << 16).view(np.float32)


class Draft:
    def __init__(self):
        self.w, self.books = load_draft("draft/model.safetensors")
        self.rope = nn.RoPE(128, traditional=False, base=500000)

    def lin(self, k, x):
        w, s, b = (
            self.w[k + "." + suffix] for suffix in ("weight", "scales", "biases")
        )
        return mx.quantized_matmul(x, w, s, b, group_size=64, bits=4)

    def norm(self, k, x):
        return mx.fast.rms_norm(x, self.w[k + ".weight"], 1e-5)

    def conv(self, key, x):
        dyn = self.lin(key + ".kernel_projection", x).reshape(-1, 2, 2, 416, 1)
        base = self.w[key + ".base_kernel"].reshape(2, 2, 416, 16)
        coeff = dyn + base

        def apply(h, i):
            h = h.reshape(-1, 416, 16)
            prev = mx.concatenate([mx.zeros_like(h[:1]), h[:-1]], axis=0)
            return (coeff[:, i, 0] * h + coeff[:, i, 1] * prev).reshape(1, -1, 6656)

        return apply(x, 0), lambda y: apply(y, 1)

    def attention(self, key, x, ctx, cache):
        pos = cache.offset
        n = ctx.shape[1]

        def proj(letter, h, heads):
            a = self.lin(key + letter + "_proj", h).reshape(1, -1, heads, 128)
            if letter != "v":
                a = self.norm(key + letter + "_norm", a)
            return a.transpose(0, 2, 1, 3)

        q = self.rope(proj("q", x, 32), offset=pos + n)
        z = mx.concatenate([ctx, x], axis=1)
        k = self.rope(proj("k", z, 8), offset=pos)
        v = proj("v", z, 8)
        k, v = cache.update_and_fetch(k, v)
        cache.trim(x.shape[1])
        att = mx.fast.scaled_dot_product_attention(q, k, v, scale=128**-0.5)
        return self.lin(key + "o_proj", att.transpose(0, 2, 1, 3).reshape(1, -1, 4096))

    def propose(self, anchor, h, cache, length, raw_embed, head):
        x = raw_embed([anchor] + [201818] * (length - 1))
        ctx = self.norm("hidden_norm", self.lin("fc", h))
        for i, c in enumerate(cache):
            p = f"layers.{i}."
            z, post = self.conv(
                p + "attention_conv", self.norm(p + "input_layernorm", x)
            )
            x = x + post(self.attention(p + "self_attn.", z, ctx, c))
            z, post = self.conv(
                p + "mlp_conv", self.norm(p + "post_attention_layernorm", x)
            )
            mlp = p + "mlp."
            a = nn.silu(self.lin(mlp + "gate_proj", z)) * self.lin(mlp + "up_proj", z)
            x = x + post(self.lin(mlp + "down_proj", a))
        hidden = self.norm("norm", x)[0, 1:]
        logits = head(hidden)
        cand = mx.argpartition(-logits, 15, axis=-1)[:, :16]
        unary = mx.take_along_axis(logits, cand, axis=-1)
        gates = hidden @ self.w["candidate_selector.hidden_projection.weight"].T
        mx.eval(cand, unary, gates)
        cand = np.asarray(cand)
        unary = np.asarray(unary).astype("f")
        gates = np.asarray(gates).astype("f")
        succ = rows(self.books["successor_codebook"], cand)
        path = [anchor]
        for i in range(length - 1):
            prev = rows(self.books["predecessor_codebook"], [path[-1]])[0]
            path.append(int(cand[i, np.argmax(unary[i] + succ[i] @ (prev * gates[i]))]))
        return path
