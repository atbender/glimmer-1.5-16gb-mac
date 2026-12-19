"""Sliding and global attention with a bounded DFlash cache."""

import argparse
import sys, json
from hashlib import sha256
from time import perf_counter as now
import numpy as np
import mlx.core as mx
from mlx_lm.models.base import create_causal_mask
from target import Target, embed, lock_mini, cfg
from mlx_lm.models.muse_glimmer import KVCache
from draft_mini import SmallDraft

STOP = (200001, 200008)


def visible(tok, ids):
    parts = tok.decode(ids, skip_special_tokens=False).split("<|start|>")
    ans = []
    for p in ["assistant" + parts[0]] + parts[1:]:
        for header in ("assistant to=user<|message|>", "assistant<|message|>"):
            if p.startswith(header):
                ans.append(p[len(header) :].split("<|eo")[0].strip())
    return "\n".join(ans)


class DraftHistory:
    sink = 256
    tail = 1792
    # A little rollback space for temporary proposals and nested benchmarks.
    slack = 512

    def __init__(self):
        self.offset = 0
        self.bank = KVCache()

    @property
    def nbytes(self):
        return self.bank.nbytes

    def select(self, x, keep):
        return mx.concatenate([x[:, :, : self.sink], x[:, :, -keep:]], axis=2)

    def update_and_fetch(self, k, v):
        # The drafter already applied RoPE using the absolute offset.
        previous = self.bank.offset
        n = k.shape[2]
        if previous >= self.sink + self.tail + self.slack + 256:
            a, b = self.bank.keys_and_values()
            self.bank = KVCache()
            self.bank.update_and_fetch(
                self.select(a, self.tail + self.slack),
                self.select(b, self.tail + self.slack),
            )
        self.offset += n
        a, b = self.bank.update_and_fetch(k, v)
        if self.bank.offset <= self.sink + self.tail + n:
            return a, b
        return self.select(a, self.tail + n), self.select(b, self.tail + n)

    def trim(self, n):
        assert 0 <= n <= self.bank.offset
        assert self.bank.offset - n >= min(self.offset - n, self.sink + self.tail)
        self.bank.trim(n)
        self.offset -= n
        return n


WINDOW = cfg.sliding_window
TYPES = cfg.layer_types
MAX_TOTAL = 17408
assert WINDOW == 2048 and TYPES == (["sliding_attention"] * 3 + ["full_attention"]) * 13


class Window:
    """Absolute RoPE position, bounded storage and rollback inside a verification block."""

    def __init__(self):
        self.offset = 0
        self.start = 0
        self.bank = KVCache()
        self.hold = None

    @property
    def nbytes(self):
        return self.bank.nbytes

    def update_and_fetch(self, k, v):
        # Compact only between blocks, retaining all keys needed by the first query.
        first = max(0, self.offset - WINDOW + 1)
        evict = first if self.hold is None else min(first, self.hold)
        if evict - self.start >= 256:
            drop = evict - self.start
            a, b = self.bank.keys_and_values()
            self.bank = KVCache()
            self.bank.update_and_fetch(a[..., drop:, :], b[..., drop:, :])
            self.start = evict
        a, b = self.bank.update_and_fetch(k, v)
        self.offset += k.shape[2]
        assert self.offset == self.start + self.bank.offset
        i = first - self.start
        return a[..., i:, :], b[..., i:, :]

    def trim(self, n):
        assert 0 <= n <= self.bank.offset and self.start <= max(
            0, self.offset - n - WINDOW + 1
        )
        self.offset -= n
        self.bank.trim(n)
        return n


def caches():
    return (
        [Window() if t == "sliding_attention" else KVCache() for t in TYPES],
        [KVCache() for _ in range(5)],
    )


class Long(Target):
    def chunk(self, ids, cache, prompt, predict):
        h = embed(self.table, ids)
        n = len(ids)
        offset = cache[0].offset
        local = (
            "causal"
            if offset + n <= WINDOW
            else create_causal_mask(
                n, offset=min(offset, WINDOW - 1), window_size=WINDOW
            )
        )
        states = []
        for i, (block, c) in enumerate(zip(self.blocks, cache)):
            h = block(h, local if isinstance(c, Window) else "causal", c)
            if i in (1, 13, 25, 37, 49):
                states.append(h)
            if i % 8 == 3:
                mx.async_eval(h)
        feats = mx.concatenate(states, -1)
        if not predict:
            mx.eval(feats, h)
            return [], feats
        pred = self.head(self.last(h[:, -1:] if prompt else h)).argmax(-1)[0]
        mx.eval(pred, feats)
        return pred.tolist(), feats

    def stage(self, h, dc):
        # Only context K and V projections survive a draft pass. Stream these
        # instead of holding five target feature maps over the whole prompt.
        d = self.draft
        ctx = d.norm("hidden_norm", d.lin("fc", h))
        banks = []
        for i, c in enumerate(dc):
            key = f"layers.{i}.self_attn."
            k = d.lin(key + "k_proj", ctx).reshape(1, -1, 8, 128)
            v = d.lin(key + "v_proj", ctx).reshape(1, -1, 8, 128)
            k = d.rope(d.norm(key + "k_norm", k).transpose(0, 2, 1, 3), offset=c.offset)
            banks.extend(c.update_and_fetch(k, v.transpose(0, 2, 1, 3)))
        mx.eval(*banks)

    def feed(self, ids, cache, dc, last):
        for j in range(0, len(ids), 32):
            predict = last and j + 32 >= len(ids)
            out, h = self.chunk(ids[j : j + 32], cache, True, predict)
            if predict:
                return out, h
            self.stage(h, dc)
        return [], None

    def answer(self, ids, cache, dc, limit, stream=False, on_tokens=None):
        total = cache[0].offset + len(ids)
        if not ids or total + limit + 8 > MAX_TOTAL:
            raise ValueError(
                f"{total} prompt tokens + {limit} output + 8 must fit within {MAX_TOTAL}"
            )
        start = now()
        out, h = self.feed(ids, cache, dc, True)
        t = now()
        shown = ""
        hist = []
        draft = verify = 0.0
        while len(out) < limit and out[-1] not in STOP:
            width = min(8, limit - len(out))
            tick = now()
            assert dc[0].offset + h.shape[1] == cache[0].offset
            trial = (
                [out[-1]]
                if width == 1
                else self.draft.propose(
                    out[-1],
                    h,
                    dc,
                    width,
                    lambda xs: embed(self.table, xs, True),
                    self.head,
                )
            )
            mid = now()
            pred, h = self.verify(trial, cache)
            draft += mid - tick
            verify += now() - mid
            for n, y in enumerate(pred, 1):
                out.append(y)
                if y in STOP or n == len(trial) or y != trial[n]:
                    break
            if n < len(trial):
                for c in cache:
                    c.trim(len(trial) - n)
                h = h[:, :n]
            hist.append(n)
            if on_tokens is not None:
                on_tokens(out)
            if stream:
                current = visible(self.tok, out)
                if current and current.startswith(shown) and not current.endswith("�"):
                    print(current[len(shown) :], end="", flush=True)
                    shown = current
        end = now()
        if stream:
            print()
        done = out[-1] in STOP
        return dict(
            prompt_tokens=total,
            generated=len(out),
            finished=done,
            answer=visible(self.tok, out) if done else "",
            digest=sha256(np.asarray(out, "<u4").tobytes()).hexdigest(),
            ttft_s=t - start,
            decode_s=end - t,
            elapsed_s=end - start,
            tok_s=(len(out) - 1) / (end - t),
            passes=len(hist),
            committed=hist,
            draft_s=draft,
            verify_s=verify,
            peak_MB=round(mx.get_peak_memory() / 1e6),
            cache_MB=round(sum(c.nbytes for c in cache + dc) / 1e6, 2),
        )


def compact_caches():
    target, _ = caches()
    return target, [DraftHistory() for _ in range(5)]


def engine():
    lock_mini()
    KVCache.step = 256
    t = now()
    d = SmallDraft()
    e = Long()
    e.draft = d
    mx.clear_cache()
    print("loaded", now() - t, file=sys.stderr)
    return e


def encode(tok, prompt):
    return tok.encode(
        tok.apply_chat_template(
            [dict(role="user", content=prompt)],
            reasoning_effort="low",
            add_generation_prompt=True,
            tokenize=False,
        ),
        add_special_tokens=False,
    )


def main(build_caches=caches):
    p = argparse.ArgumentParser()
    p.add_argument(
        "--tokens", type=int, default=768, choices=range(1, MAX_TOTAL - 8), metavar="N"
    )
    args = p.parse_args()
    q = sys.stdin.read().strip()
    if not q:
        p.error("empty prompt")
    e = engine()
    ids = encode(e.tok, q)
    print(f"{len(ids)} prompt tokens", file=sys.stderr)
    try:
        r = e.answer(ids, *build_caches(), args.tokens, True)
    except ValueError as err:
        p.error(str(err))
    if not r["finished"]:
        print("Token limit reached", file=sys.stderr)
    del r["answer"], r["committed"], r["digest"]
    print(json.dumps(r), file=sys.stderr)


if __name__ == "__main__":
    main(compact_caches)
