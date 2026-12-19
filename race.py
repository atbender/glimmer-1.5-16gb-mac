"""M1 short-context greedy verification runner, including rejected draft work in timings."""

import argparse
import fcntl
import hashlib
import json
import sys
from time import perf_counter as now

from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.muse_glimmer import KVCache
from transformers import AutoTokenizer

from dflash import Draft
from prefix import get_prefix
from run import (
    Linear,
    cfg,
    embed,
    layer,
    mx,
    norm,
    np,
    read,
    visible,
)

STOP = (200001, 200008)


class Engine:
    def __init__(self, enable):
        self.tok = AutoTokenizer.from_pretrained(".", local_files_only=True)

        def get(k):
            w = mx.load(f"mixed/{k}.safetensors")
            mx.eval(w)
            return w

        self.blocks = [layer(i, get(i)) for i in range(52)]
        w = get("head")
        self.head = Linear(w, "output")
        self.last = norm(w, "output_norm", cfg.rms_norm_eps)
        self.table = read("token_embd")
        if enable:
            self.draft = Draft()

    def verify(self, ids, cache, prompt=False):
        h = embed(self.table, ids)
        mask = create_attention_mask(h, cache[0])
        states = []
        for i, (block, c) in enumerate(zip(self.blocks, cache)):
            h = block(h, mask, c)
            if i in [1, 13, 25, 37, 49]:
                states.append(h)
        feats = mx.concatenate(states, axis=-1)
        pred = self.head(self.last(h[:, -1:] if prompt else h)).argmax(-1)[0]
        mx.eval(pred, feats)
        return pred.tolist(), feats

    def generate(self, q, size, limit, pretty=False, prefix=False, direct=False):
        tok = self.tok
        chat = tok.apply_chat_template(
            [dict(role="user", content=q)],
            reasoning_effort="low",
            add_generation_prompt=True,
            tokenize=False,
        )
        preamble = " to=user<|message|>" if direct else ""
        if direct and not chat.endswith("<|start|>assistant"):
            raise ValueError("Unexpected assistant header")
        ids = tok.encode(chat + preamble, add_special_tokens=False)

        def show(generated):
            if direct:
                return (
                    tok.decode(generated, skip_special_tokens=False)
                    .split("<|eo")[0]
                    .strip()
                )
            return visible(tok, generated)

        if len(ids) + limit + size > 2048:
            raise ValueError("context exceeds 2048")
        cache = [KVCache() for _ in range(52)]
        dcache = [KVCache() for _ in range(5)]
        start = now()
        pieces, offset, hit = get_prefix(self, ids, cache) if prefix else ([], 0, False)
        for j in range(offset, len(ids), 64):
            out, h = self.verify(ids[j : j + 64], cache, True)
            pieces.append(h)
        h = mx.concatenate(pieces, axis=1)
        del pieces
        t = now()
        shown = ""
        hist = []
        dt = vt = 0.0
        while len(out) < limit and out[-1] not in STOP:
            width = min(size, limit - len(out))
            tick = now()
            if width == 1:
                trial = [out[-1]]
            else:
                assert dcache[0].offset + h.shape[1] == cache[0].offset
                trial = self.draft.propose(
                    out[-1],
                    h,
                    dcache,
                    width,
                    lambda xs: embed(self.table, xs, True),
                    self.head,
                )
            verify_start = now()
            pred, h = self.verify(trial, cache)
            dt += verify_start - tick
            vt += now() - verify_start
            for n, y in enumerate(pred, 1):
                out.append(y)
                if y in STOP or n == len(trial) or y != trial[n]:
                    break
            if n < len(trial):
                for c in cache:
                    c.trim(len(trial) - n)
                h = h[:, :n]
            hist.append(n)
            if len(hist) % 16 == 0 or len(hist) == 1:
                print(
                    f"{len(hist)} passes, {len(out) - 1} tokens, {(len(out) - 1) / (now() - t):.2f} tok/s",
                    file=sys.stderr,
                    flush=True,
                )
            if pretty:
                current = show(out)
                if current and current.startswith(shown) and not current.endswith("�"):
                    print(current[len(shown) :], end="", flush=True)
                    shown = current
        end = now()
        if pretty:
            print(flush=True)
        return dict(
            prompt=q,
            direct=direct,
            width=size,
            cache_hit=hit,
            ttft_s=round(t - start, 3),
            elapsed_s=round(end - start, 3),
            decode_s=round(end - t, 4),
            generated=len(out),
            finished=out[-1] in STOP,
            tok_s=round((len(out) - 1) / (end - t), 4),
            draft_s=round(dt, 4),
            verify_s=round(vt, 4),
            passes=len(hist),
            committed=hist,
            peak_MB=round(mx.get_peak_memory() / 1e6),
            digest=hashlib.sha256(np.array(out, "<u4").tobytes()).hexdigest(),
            answer=show(out),
        )


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=8, choices=range(1, 17))
    ap.add_argument("--tokens", type=int, default=192)
    ap.add_argument("--direct", action="store_true")
    ap.add_argument("--prefix", action="store_true")
    ap.add_argument("--pretty", action="store_true")
    ap.add_argument("prompts", nargs="*")
    args = ap.parse_args()
    lock = open(".race.lock", "a")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        raise SystemExit("A Glimmer run is already using the mini.")
    assert args.tokens > 0
    mx.set_wired_limit(11_780_000_000)
    mx.set_cache_limit(60_000_000)
    start = now()
    eng = Engine(args.size > 1)
    print(
        f"Loaded in {now() - start:.2f}s · {mx.get_active_memory() / 1e9:.2f}GB",
        file=sys.stderr,
        flush=True,
    )
    for q in args.prompts or [sys.stdin.read()]:
        r = eng.generate(
            q, args.size, args.tokens, args.pretty, args.prefix, args.direct
        )
        if args.pretty:
            print(
                f"{r['generated']} tokens · {r['tok_s']} tok/s · {r['elapsed_s']}s",
                file=sys.stderr,
            )
            if not r["finished"]:
                print("Token limit reached.", file=sys.stderr)
        else:
            print(json.dumps(r), flush=True)
