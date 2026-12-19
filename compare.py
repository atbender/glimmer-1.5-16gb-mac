"""Stream one layer at a time to compare predictions with the source's 4-bit codes."""

import math
from pathlib import Path

from transformers import AutoTokenizer

from convert import quant
from run import Linear, cfg, embed, json, layer, mx, norm, read


def reference(i, weights):
    ref = weights.copy()
    for k in ["ffn_up", "ffn_gate", "ffn_down"]:
        packed = quant(read(f"blk.{i}.{k}"), 4, 128)
        ref.update({k + "." + s: v for s, v in packed.items()})
    m = layer(i, ref)
    for op in (m.mlp.up_proj, m.mlp.gate_proj, m.mlp.down_proj):
        op.bits, op.gs = 4, 128
    return m


def compare():
    tok = AutoTokenizer.from_pretrained(".", local_files_only=True)
    samples = [
        "The city council voted to close the eastern bridge for repairs. Starting on Monday, all traffic will use the western bridge until the work is complete. The contractor expects the road to reopen by the end of September. Several sections are under review for further repairs next year.",
        "def longest_word(words):\n    if not words:\n        return None\n    return max(words, key=len)\n\nassert longest_word(['car', 'bicycle', 'bus']) == 'bicycle'\nassert longest_word([]) is None\n",
        "Each tray holds 12 apples. Four full trays contain 4 × 12 = 48 apples. If the baker uses 18 apples for the pies, there are 48 - 18 = 30 apples left. Dividing them equally between three bowls leaves ten per bowl.",
        "Depois de terminar o trabalho, fui correr na praia. O vento estava forte, mas a vista era tão bonita que resolvi continuar por mais alguns quilômetros antes de voltar para casa. Cheguei pouco antes do pôr do sol, cansado e feliz.",
    ]
    ids = [[200000] + tok.encode(t, add_special_tokens=False)[:40] for t in samples]
    assert all(len(x) >= 41 for x in ids), list(map(len, ids))
    ref = mx.concatenate([embed(read("token_embd"), x[:-1]) for x in ids])
    test = ref
    for i in range(52):
        p = Path("mixed") / f"{i}.safetensors"
        w = mx.load(str(p))
        ref = reference(i, w)(ref, mask="causal")
        test = layer(i, w)(test, mask="causal")
        mx.eval(ref, test)
        del w
        if i % 8 == 0:
            print("evaluated through layer", i, flush=True)
    w = mx.load("mixed/head.safetensors")
    last = norm(w, "output_norm", cfg.rms_norm_eps)
    head = Linear(w, "output")

    def lp(h):
        logits = head(last(h)).astype(mx.float32) * cfg.output_multiplier
        cap = cfg.final_logit_softcapping
        logits = mx.tanh(logits / cap) * cap
        return logits - mx.logsumexp(logits, axis=-1, keepdims=True)

    a, b = lp(ref), lp(test)
    y = mx.array([x[1:] for x in ids])
    correct = (a.argmax(-1) == b.argmax(-1)).sum(axis=1).tolist()
    kl = (mx.exp(a) * (a - b)).sum(-1).mean(-1).tolist()

    def nll(z):
        return (-mx.take_along_axis(z, y[:, :, None], axis=-1)).mean((1, 2)).tolist()

    r, t = nll(a), nll(b)
    print(
        json.dumps(
            dict(
                positions=y.size,
                top_matches=correct,
                mean_kl_nats=kl,
                reference_nll=r,
                mixed_nll=t,
                ppl_ratio=math.exp((sum(t) - sum(r)) / 4),
            )
        ),
        flush=True,
    )


if __name__ == "__main__":
    mx.set_cache_limit(128_000_000)
    compare()
