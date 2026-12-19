"""Stream Glimmer BF16. Fit EXL3 up and gate using only the calibration subset.

Standalone CUDA recipe. The original run also scored independent BF16 examples."""

import json
import os
import random
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import save_file
import exllamav3.modules.quant.exl3_lib.quantize as ex
from tokenizers import Tokenizer

torch.set_num_threads(4)
torch.set_grad_enabled(False)
torch.manual_seed(31)
index = json.load(open("model.safetensors.index.json"))["weight_map"]
base = "model.language_model."
tok = Tokenizer.from_file("tokenizer.json")
rng = random.Random(785)


def get(k):
    fn = Path(index[k])
    if not fn.is_file():
        raise FileNotFoundError(fn)
    with safe_open(fn, framework="pt", device="cpu") as f:
        return f.get_tensor(k).cuda()


def rms(x, w=None, eps=1e-5):
    h = x.float()
    h *= torch.rsqrt((h * h).mean(-1, keepdim=True) + eps)
    if w is not None:
        h *= w.float()
    return h.bfloat16()


def rope(x):
    a, b = x.float().chunk(2, -1)
    return torch.cat([a * C - b * S, b * C + a * S], dim=-1).bfloat16()


T = 256
angle = torch.arange(T, device="cuda")[:, None] * 500000.0 ** (
    -torch.arange(64, device="cuda") / 64
)
C, S = angle.cos(), angle.sin()


def calset():
    seq = []
    for kind in ("c4", "wiki", "code", "multilingual", "technical", "tiny"):
        txt = Path(os.environ["CAL_DIR"], kind + ".utf8").read_text()
        for j in range(12):
            offset = rng.randrange(len(txt) - 4096)
            v = tok.encode(txt[offset : offset + 4096], add_special_tokens=False).ids
            assert len(v) >= T
            seq.append([200000] + v[: T - 1])
    return seq


def setup():
    seq = calset()
    return rms(get(base + "embed_tokens.weight")[torch.tensor(seq, device="cuda")])


def forward(i, h):
    root = base + f"layers.{i}."

    def load(k):
        return get(root + k + ".weight")

    def norm(k, x, post=False):
        return rms(x, load(k).float() + 1.0, 1e-8 if post else 1e-5)

    a = norm("input_layernorm", h)

    def att(key, heads):
        z = (
            F.linear(a, load("self_attn." + key + "_proj"))
            .view(h.shape[0], T, heads, 128)
            .transpose(1, 2)
        )
        if key != "v":
            z = rms(z)
            if key == "q":
                z = z * 3.87
            if i % 4 != 3:
                z = rope(z)
        return z

    q, k, v = att("q", 32), att("k", 2), att("v", 2)
    z = (
        F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=True)
        .transpose(1, 2)
        .reshape(h.shape[0], T, 4096)
    )
    z *= F.linear(a, load("self_attn.gate_proj")).sigmoid()
    h = h + norm(
        "post_attention_layernorm", F.linear(z, load("self_attn.o_proj")), True
    )
    x = norm("pre_feedforward_layernorm", h)
    del a, q, k, v, z
    # Calibration 64 sequences, selection 8.
    xx = x[:64].reshape(-1, 6656).float()
    H = dict(H=xx.T @ xx, count=len(xx), finalized=False)
    del xx
    result = {}
    packed = {}
    proxy = []
    for name in ("gate", "up"):
        w = load(f"mlp.{name}_proj")
        a = F.linear(x, w)
        args = dict(
            K=3,
            mcg=True,
            apply_out_scales=True,
            devices=[0],
            seed=100 + i * 2 + (name == "up"),
        )
        t = time.time()
        wq, err, bundle = ex.quantize_exl3(w.T.contiguous().float(), H, args, True)
        assert not args["q_fallback"] and torch.isfinite(wq).all()
        proxy.append(float(err))
        print(i, name, "error", err, "seconds", time.time() - t, flush=True)
        qout = x[64:72] @ wq.bfloat16()
        result[name] = (a, qout)
        packed.update({name + "." + k: v.cpu().contiguous() for k, v in bundle.items()})
        if i == 0:
            test = x[64, 0:1].float()
            packed[name + ".check_x"] = test.cpu()
            packed[name + ".check_y"] = (test @ wq).cpu()
        del w, wq, bundle
    down = load("mlp.down_proj")

    def ffn(g, u):
        return norm("post_feedforward_layernorm", F.linear(F.silu(g) * u, down), True)

    out = ffn(result["gate"][0], result["up"][0])
    approx = ffn(result["gate"][1], result["up"][1])
    ref = out[64:72].float()
    score = float((approx.float() - ref).square().mean() / ref.square().mean())
    assert 0 <= score < 10
    return h + out, packed, dict(layer=i, score=score, proxy=proxy)


if __name__ == "__main__":
    if any(Path(".").glob("e[0-9][0-9].safetensors")) or Path("keep.json").exists():
        raise SystemExit("Use a clean BF16 directory. Existing results found.")
    h = setup()
    scores = []
    for i in range(52):
        h, w, m = forward(i, h)
        save_file(w, f"e{i:02}.safetensors")
        scores.append(m)
        Path("layers.json").write_text(json.dumps(scores, indent=2))
    keep = sorted(r["layer"] for r in sorted(scores, key=lambda r: -r["score"])[:12])
    Path("keep.json").write_text(json.dumps(keep))
    print("Keep these layers at four bits", keep)
