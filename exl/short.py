"""Eight-position branch verification with public-header reuse."""

import argparse
import json
import sys
from hashlib import sha256
from pathlib import Path
from time import perf_counter as now
import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.muse_glimmer import KVCache
from target import Target, embed, lock_mini
from horizon import STOP, visible
from draft_mini import Branch, SmallDraft


class Positions:
    def __init__(self, rope):
        self.rope = rope
        self.offsets = None

    def __call__(self, x, offset=0):
        if self.offsets is None:
            return self.rope(x, offset=offset)
        return self.rope(x.transpose(2, 1, 0, 3), offset=self.offsets).transpose(
            2, 1, 0, 3
        )


def template(engine, ids, cache):
    """Only cache exact prefix matches, never persist state to disk."""
    if not hasattr(engine, "template_ids"):
        header = engine.tok.apply_chat_template(
            [{"role": "user", "content": ""}],
            reasoning_effort="low",
            add_generation_prompt=True,
            tokenize=False,
        )
        public, marker, _ = header.partition("<|start|>user")
        engine.template_ids = (
            engine.tok.encode(public, add_special_tokens=False)[:128] if marker else []
        )
    prefix = engine.template_ids
    if len(prefix) != 128 or len(ids) <= 128 or ids[:128] != prefix:
        return [], 0, False
    if hasattr(engine, "template_cache"):
        features, states = engine.template_cache
        for c, state in zip(cache, states, strict=True):
            c.state = state
        return [features], 128, True
    features = mx.concatenate(
        [engine.verify(prefix[j : j + 64], cache, True)[1] for j in (0, 64)], axis=1
    )
    # All caches end exactly at their capacity. KVCache must allocate a fresh
    # bank on the next update, so appending a request cannot mutate the prefix.
    assert all(c.offset == c.keys.shape[2] == c.values.shape[2] == 128 for c in cache)
    engine.template_cache = features, [c.state for c in cache]
    return [features], 128, False


class Tree(Target):
    def chunk(self, ids, cache, prompt, predict):
        h = embed(self.table, ids)
        mask = create_attention_mask(h, cache[0])
        states = []
        for i, (block, c) in enumerate(zip(self.blocks, cache)):
            h = block(h, mask, c)
            if i in (1, 13, 25, 37, 49):
                states.append(h)
            if prompt and i % 4 == 3:
                mx.eval(h)
            elif not prompt and i % 10 == 0:
                mx.async_eval(h)
        feats = mx.concatenate(states, axis=-1)
        if not predict:
            mx.eval(feats, h)
            return [], feats
        pred = self.head(self.last(h[:, -1:] if prompt else h)).argmax(-1)[0]
        mx.eval(pred, feats)
        return pred.tolist(), feats

    def verify(self, ids, cache, prompt=False):
        if not isinstance(ids, Branch) or ids.depths[-1] == len(ids) - 1:
            return super().verify(ids, cache, prompt)
        if not hasattr(self, "positions"):
            self.positions = []
            for b in self.blocks:
                if b.self_attn.use_rope:
                    pos = Positions(b.self_attn.rope)
                    self.positions.append(pos)
                    b.self_attn.rope = pos
        n = len(ids)
        offset = cache[0].offset
        positions = mx.array(ids.depths) + offset
        allowed = np.zeros((n, offset + n), dtype=bool)
        allowed[:, :offset] = True
        children = [{} for _ in range(n)]
        for i, p in enumerate(ids.parents):
            if p >= 0:
                children[p][ids[i]] = i
                allowed[i, offset:] = allowed[p, offset:]
            allowed[i, offset + i] = True
        mask = mx.array(allowed)
        for pos in self.positions:
            pos.offsets = positions
        h = embed(self.table, ids)
        states = []
        for i, (block, c) in enumerate(zip(self.blocks, cache)):
            h = block(h, mask, c)
            if i in (1, 13, 25, 37, 49):
                states.append(h)
            if i % 10 == 0:
                mx.async_eval(h)
        feats = mx.concatenate(states, axis=-1)
        scores = self.head(self.last(h)).argmax(-1)[0]
        mx.eval(scores, feats)
        pred = scores.tolist()
        for pos in self.positions:
            pos.offsets = None
        chosen = [0]
        while pred[chosen[-1]] in children[chosen[-1]]:
            chosen.append(children[chosen[-1]][pred[chosen[-1]]])
        keep = len(chosen)
        if chosen != list(range(keep)):
            ix = mx.array(chosen)
            feats = mx.take(feats, ix, axis=1)
            for c in cache:
                for bank in (c.keys, c.values):
                    copy = mx.take(bank, ix + offset, axis=2)
                    bank[:, :, offset : offset + keep, :] = copy
        # The parent loop takes the chosen chain, then trims all sibling slots.
        ids[:] = [ids[i] for i in chosen] + [-1] * (n - keep)
        return [pred[i] for i in chosen], feats

    def generate(self, q, size, limit, pretty=False):
        tok = self.tok
        chat = tok.apply_chat_template(
            [dict(role="user", content=q)],
            reasoning_effort="low",
            add_generation_prompt=True,
            tokenize=False,
        )
        ids = tok.encode(chat, add_special_tokens=False)

        def show(generated):
            return visible(tok, generated)

        if len(ids) + limit + size > 2048:
            raise ValueError("context exceeds 2048")
        cache = [KVCache() for _ in range(52)]
        dcache = [KVCache() for _ in range(5)]
        start = now()
        pieces, offset, hit = template(self, ids, cache)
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
            digest=sha256(np.array(out, "<u4").tobytes()).hexdigest(),
            answer=show(out),
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--tokens", type=int, default=768, choices=range(1, 1801), metavar="N"
    )
    flags = parser.add_mutually_exclusive_group()
    flags.add_argument("--session", action="store_true")
    flags.add_argument("--bench", action="store_true")
    args = parser.parse_args()
    lock_mini()
    KVCache.step = 64
    start = now()
    draft = SmallDraft(branch=True)
    e = Tree()
    e.draft = draft
    mx.clear_cache()
    print(f"Loaded in {now() - start:.2f}s", file=sys.stderr)
    if args.bench:
        prompts = json.loads(Path(__file__).with_name("suite.json").read_text())
        count = 0
        seconds = 0.0
        for k, q in prompts.items():
            cap = 384 if k.startswith("S") else 1024
            r = e.generate(q, 8, cap)
            count += r["generated"] - 1
            seconds += r["decode_s"]
            print(json.dumps(dict(case=k, cap=cap, **r)), flush=True)
        print(
            f"{count} timed tokens / {seconds:.3f}s = {count / seconds:.3f} tok/s",
            file=sys.stderr,
        )
        return
    if args.session:
        print("One independent request per line. /quit to exit.", file=sys.stderr)
    for line in sys.stdin if args.session else [sys.stdin.read()]:
        q = line.strip()
        if not q:
            continue
        if args.session and q == "/quit":
            break
        try:
            r = e.generate(q, 8, args.tokens, pretty=True)
        except ValueError as err:
            if not args.session or "context exceeds" not in str(err):
                raise
            print(err, file=sys.stderr)
            continue
        print(
            f"{r['generated']} tokens · {r['tok_s']:.2f} tok/s · {r['elapsed_s']:.1f}s",
            file=sys.stderr,
        )
        if not r["finished"]:
            print("Token limit reached", file=sys.stderr)


if __name__ == "__main__":
    main()
