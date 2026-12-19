"""Short-context, greedy MLX text inference on the M1. All generation stays local."""

import json

import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.muse_glimmer import DecoderLayer, ModelArgs

from convert import read, spec

cfg = ModelArgs.from_dict(json.load(open("config.json")))
assert (
    cfg.num_hidden_layers == 52 and cfg.head_dim == 128 and cfg.sliding_window == 2048
)


class Linear(nn.Module):
    def __init__(self, w, key):
        super().__init__()
        self.params_q = tuple(w[key + "." + s] for s in ("weight", "scales", "biases"))
        self.bits, self.gs = spec(key)

    def __call__(self, x):
        return mx.quantized_matmul(
            x, *self.params_q, bits=self.bits, group_size=self.gs
        )


def norm(w, key, eps):
    m = nn.RMSNorm(cfg.hidden_size, eps=eps)
    m.weight = w[key]
    return m


def layer(i, w):
    # GGUF uses the interleaved RoPE layout and has folded the +1 into norms.
    m = DecoderLayer(cfg, i)
    for k, a in [("q", "q"), ("k", "k"), ("v", "v"), ("gate", "gate"), ("output", "o")]:
        setattr(m.self_attn, a + "_proj", Linear(w, "attn_" + k))
    if m.self_attn.use_rope:
        m.self_attn.rope = nn.RoPE(
            cfg.head_dim, traditional=True, base=cfg.layer_rope_theta[i]
        )
    for k in ("up", "gate", "down"):
        setattr(m.mlp, k + "_proj", Linear(w, "ffn_" + k))
    m.input_layernorm = norm(w, "attn_norm", cfg.rms_norm_eps)
    m.post_attention_layernorm = norm(w, "post_attention_norm", cfg.post_norm_eps)
    m.pre_feedforward_layernorm = norm(w, "ffn_norm", cfg.rms_norm_eps)
    m.post_feedforward_layernorm = norm(w, "post_ffw_norm", cfg.post_norm_eps)
    return m


def embed(table, ids, raw=False):
    # The entire embedding matrix stays mapped on disk. Only gather requested rows.
    f = np.ascontiguousarray(table[ids]).reshape(-1, 144)
    d = f[:, :2].view(np.float16).astype(np.float32)
    b = f[:, 2:4].view(np.float16).astype(np.float32)
    t = f[:, 4:16]
    scales = np.concatenate(
        [t[:, :4] & 63, (t[:, 8:] & 15) | ((t[:, :4] >> 6) << 4)], axis=1
    )
    mins = np.concatenate(
        [t[:, 4:8] & 63, (t[:, 8:] >> 4) | ((t[:, 4:8] >> 6) << 4)], axis=1
    )
    q = f[:, 16:].reshape(-1, 4, 32)
    qs = np.stack([q & 15, q >> 4], axis=2).reshape(-1, 8, 32)
    out = qs * (d * scales)[:, :, None] - (b * mins)[:, :, None]
    x = mx.array(out.reshape(1, len(ids), cfg.hidden_size).astype(np.float16))
    return x if raw else mx.fast.rms_norm(x, None, cfg.rms_norm_eps)


def load(n):
    def weights(k):
        w = mx.load(f"mixed/{k}.safetensors")
        mx.eval(w)
        return w

    blocks = [layer(i, weights(i)) for i in range(n)]
    w = weights("head")
    last = norm(w, "output_norm", cfg.rms_norm_eps)
    head = Linear(w, "output")
    table = read("token_embd")

    def step(ids, cache):
        h = embed(table, ids)
        mask = create_attention_mask(h, cache[0])
        for block, c in zip(blocks, cache):
            h = block(h, mask, c)
        return mx.argmax(head(last(h[:, -1, :])), axis=-1).item()

    return step


def visible(tok, ids):
    parts = tok.decode(ids, skip_special_tokens=False).split("<|start|>")
    ans = []
    for p in ["assistant" + parts[0]] + parts[1:]:
        for header in ("assistant to=user<|message|>", "assistant<|message|>"):
            if p.startswith(header):
                ans.append(p[len(header) :].split("<|eo")[0].strip())
    return "\n".join(ans)
