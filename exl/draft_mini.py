"""DFlash2 three-bit drafter, tiled candidate selection and branch scoring."""

import sys, heapq
from pathlib import Path
import mlx.core as mx
import mlx.nn as nn
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from dflash import Draft, rows


def top16(logits):
    # No entry outside its tile's top 16 can beat the global top 16.
    n, width = logits.shape
    tile = 1024
    padded = mx.pad(
        logits, ((0, 0), (0, (-width) % tile)), constant_values=-float("inf")
    )
    z = -padded.reshape(n, -1, tile)
    local = mx.argpartition(z, 15, axis=-1)[..., :16]
    values = mx.take_along_axis(z, local, axis=-1).reshape(n, -1)
    ids = (local + mx.arange(z.shape[1], dtype=local.dtype)[:, None] * tile).reshape(
        n, -1
    )
    return mx.take_along_axis(
        ids, mx.argpartition(values, 15, axis=-1)[:, :16], axis=-1
    )


class Branch(list):
    pass


TEMP = 0.9


def expand(anchor, cand, unary, gates, succ, book):
    path = Branch([anchor])
    parents = [-1]
    depths = [0]
    heap = []

    def push(i, score):
        d = depths[i]
        if d >= len(cand):
            return
        prev = rows(book, [path[i]])[0]
        logit = unary[d] + succ[d] @ (prev * gates[d])
        costs = (logit.max() - logit) / TEMP
        total = np.log(np.exp(-costs).sum())
        for j in np.argsort(costs)[:3]:
            heapq.heappush(heap, (score + float(total + costs[j]), i, int(cand[d, j])))

    push(0, 0.0)
    for j in range(len(cand)):
        score, parent, token = heapq.heappop(heap)
        parents.append(parent)
        depths.append(depths[parent] + 1)
        path.append(token)
        if j + 1 < len(cand):
            push(j + 1, score)
    path.depths = depths
    path.parents = parents
    return path


class SmallDraft(Draft):
    def __init__(self, branch=False):
        self.branch = branch
        super().__init__()
        for name in list(self.w):
            if not name.endswith(".scales"):
                continue
            k = name[:-7]
            keys = [k + "." + suffix for suffix in ("weight", "scales", "biases")]
            w, s, b = [self.w[a] for a in keys]
            if w.dtype != mx.uint32:
                continue
            result = [[], [], []]
            for i in range(0, w.shape[0], 512):
                x = mx.dequantize(
                    w[i : i + 512],
                    s[i : i + 512],
                    b[i : i + 512],
                    group_size=64,
                    bits=4,
                )
                parts = mx.quantize(x, group_size=64, bits=3)
                mx.eval(*parts)
                for r, v in zip(result, parts):
                    r.append(v)
            for key, r in zip(keys, result):
                self.w[key] = mx.concatenate(r)
                mx.eval(self.w[key])
        mx.clear_cache()

    def lin(self, k, x):
        w, s, b = (
            self.w[k + "." + suffix] for suffix in ("weight", "scales", "biases")
        )
        return mx.quantized_matmul(x, w, s, b, group_size=64, bits=3)

    def propose(self, anchor, h, cache, length, raw_embed, head):
        x = raw_embed([anchor] + [201818] * (length - 1))
        ctx = self.norm("hidden_norm", self.lin("fc", h))
        if self.branch:
            mx.async_eval(ctx)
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
        if self.branch:
            mx.async_eval(hidden)
        logits = head(hidden)
        cand = top16(logits)
        unary = mx.take_along_axis(logits, cand, axis=-1)
        gates = hidden @ self.w["candidate_selector.hidden_projection.weight"].T
        mx.eval(cand, unary, gates)
        cand = np.asarray(cand)
        unary = np.asarray(unary).astype("f")
        gates = np.asarray(gates).astype("f")
        succ = rows(self.books["successor_codebook"], cand)
        if self.branch:
            return expand(
                anchor, cand, unary, gates, succ, self.books["predecessor_codebook"]
            )
        path = [anchor]
        for i in range(length - 1):
            prev = rows(self.books["predecessor_codebook"], [path[-1]])[0]
            path.append(int(cand[i, np.argmax(unary[i] + succ[i] @ (prev * gates[i]))]))
        return path
